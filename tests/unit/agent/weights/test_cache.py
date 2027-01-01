"""The box's model cache deletes least recently used, unprotected models to make room,
and refuses (disk_full) before deleting anything when even that would not be enough."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from trishool_miner.agent.weights.cache import ModelCache, room_needed
from trishool_miner.agent.weights.errors import WeightsError
from trishool_miner.protocol.messages import MAX_DISK_MODELS, MAX_PARTIALS, check_body

CAPACITY = 1000


def fake_usage(models: Path):
    """A 1000-byte disk whose only contents are the model folders."""

    def usage(_path: Path) -> tuple[int, int]:
        used = sum(p.stat().st_size for p in models.rglob("*") if p.is_file())
        return CAPACITY, CAPACITY - used

    return usage


def put(cache: ModelCache, name: str, size: int, used_at: float) -> None:
    folder = cache.models_dir / name
    folder.mkdir(parents=True)
    (folder / "w.bin").write_bytes(b"x" * size)
    cache.mark_used(name, now=used_at)


@pytest.fixture
def cache(tmp_path: Path) -> ModelCache:
    models = tmp_path / "models"
    models.mkdir()
    return ModelCache(tmp_path, usage=fake_usage(models))


def test_room_needed_is_the_missing_bytes_plus_a_5_percent_margin() -> None:
    assert room_needed(total=760, have=0) == 760 + 38
    assert room_needed(total=760, have=700) == 60 + 38
    assert room_needed(total=760, have=800) == 38


def test_enough_free_space_deletes_nothing(cache: ModelCache) -> None:
    put(cache, "old", 300, used_at=1)

    assert cache.plan_room(500, protected=set()) == []


def test_the_least_recently_used_unprotected_model_goes_first(cache: ModelCache) -> None:
    put(cache, "oldest", 200, used_at=1)
    put(cache, "newer", 200, used_at=2)
    put(cache, "serving", 300, used_at=3)

    victims = cache.plan_room(500, protected={"serving"})

    assert victims == ["oldest"]


def test_deletes_as_many_as_needed_oldest_first(cache: ModelCache) -> None:
    put(cache, "a", 200, used_at=1)
    put(cache, "b", 200, used_at=2)
    put(cache, "serving", 300, used_at=3)

    assert cache.plan_room(650, protected={"serving"}) == ["a", "b"]


def test_never_plans_to_delete_a_protected_model(cache: ModelCache) -> None:
    put(cache, "rollback", 200, used_at=1)
    put(cache, "other", 200, used_at=2)
    put(cache, "serving", 300, used_at=3)

    assert cache.plan_room(500, protected={"serving", "rollback"}) == ["other"]


def test_not_enough_even_after_deleting_everything_unprotected_refuses_and_deletes_nothing(
    cache: ModelCache,
) -> None:
    put(cache, "other", 100, used_at=1)
    put(cache, "serving", 600, used_at=2)

    with pytest.raises(WeightsError) as err:
        cache.plan_room(500, protected={"serving"})

    assert err.value.code == "disk_full"
    assert sorted(m.name for m in cache.models()) == ["other", "serving"]


def test_the_serving_model_is_deleted_last_when_it_is_not_protected(cache: ModelCache) -> None:
    put(cache, "other", 100, used_at=1)
    put(cache, "serving", 600, used_at=2)

    assert cache.plan_room(800, protected=set()) == ["other", "serving"]


def test_folders_named_first_are_deleted_before_any_other(cache: ModelCache) -> None:
    """Under `replace` the serving model goes first, room or not; others only if needed."""
    put(cache, "old", 100, used_at=1)
    put(cache, "serving", 300, used_at=2)

    assert cache.plan_room(500, protected=set(), first=["serving"]) == ["serving"]
    assert cache.plan_room(950, protected=set(), first=["serving"]) == ["serving", "old"]


def test_remove_deletes_the_folders_and_frees_the_space(cache: ModelCache) -> None:
    put(cache, "a", 200, used_at=1)
    put(cache, "b", 200, used_at=2)

    cache.remove(["a"])

    assert [m.name for m in cache.models()] == ["b"]
    assert cache.usage()[1] == CAPACITY - 200


def test_report_lists_each_model_folder_with_its_bytes(cache: ModelCache) -> None:
    put(cache, "rel-1", 200, used_at=1)
    put(cache, "hf-abc", 300, used_at=2)

    assert cache.report() == {"rel-1": 200, "hf-abc": 300}


def test_partial_downloads_count_as_bytes_of_their_model(cache: ModelCache) -> None:
    put(cache, "rel-1", 200, used_at=1)
    (cache.models_dir / "rel-1" / "x.bin.partial").write_bytes(b"x" * 50)

    assert cache.folder_bytes("rel-1") == 250
    assert cache.folder_bytes("missing") == 0


@pytest.mark.parametrize("gone_at_read", [1, 2])
def test_a_file_removed_while_its_folder_is_measured_is_not_an_error(
    cache: ModelCache, monkeypatch: pytest.MonkeyPatch, gone_at_read: int
) -> None:
    """A parallel download renames or deletes `<file>.partial` while a status report measures
    its folder: a file listed a moment ago is gone when it is read (at the first or a later
    read of it). The size counts what is still there; it once raised and failed the whole load
    as `internal_error`."""
    put(cache, "hf-new", 100, used_at=1)
    partial = cache.models_dir / "hf-new" / "config.json.partial"
    partial.write_bytes(b"x" * 40)
    read = Path.stat
    reads = []

    def gone_when_read(path: Path, **kwargs: bool) -> os.stat_result:
        if path == partial:
            reads.append(path)
            if len(reads) == gone_at_read:
                os.unlink(path)  # the download moved it just before this read
        return read(path, **kwargs)

    monkeypatch.setattr(Path, "stat", gone_when_read)

    size = cache.folder_bytes("hf-new")

    assert size == 100 + (40 if os.path.exists(partial) else 0)


def test_every_change_bumps_the_version(cache: ModelCache) -> None:
    start = cache.version
    put(cache, "a", 10, used_at=1)
    after_use = cache.version
    cache.remove(["a"])

    assert start < after_use < cache.version


def test_report_follows_a_folder_that_grows_while_it_downloads(cache: ModelCache) -> None:
    """A download in progress grows its folder without any other change: the list re-measures
    and bumps the version, so the heartbeat sends the new size (it once froze at the first
    size seen until the model loaded)."""
    put(cache, "hf-new", 100, used_at=1)
    first = cache.report()
    before = cache.version
    (cache.models_dir / "hf-new" / "x.bin.partial").write_bytes(b"x" * 400)

    assert first == {"hf-new": 100}
    assert cache.report() == {"hf-new": 500}
    assert cache.version > before


def test_an_unchanged_disk_keeps_its_version(cache: ModelCache) -> None:
    put(cache, "rel-1", 100, used_at=1)
    cache.report()
    before = cache.version

    cache.report()

    assert cache.version == before


# ---- partial downloads (box state: inventory and the start-up sweep) --------------------------

NOW = 1_000_000_000.0
DAY = 24 * 3600


def partial(cache: ModelCache, name: str, size: int, age_s: float) -> Path:
    path = cache.models_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    os.utime(path, (NOW - age_s, NOW - age_s))
    return path


def test_partials_lists_each_unfinished_download_by_its_path_under_models(
    cache: ModelCache,
) -> None:
    partial(cache, "rel-1/a.bin.partial", 7, 0)
    partial(cache, "rel-1/a.bin.partial.json", 2, 0)  # a sidecar is not a download
    partial(cache, "rel-1/done.bin", 3, 0)

    found = [(p.name, p.size) for p in cache.partials()]

    assert found == [("rel-1/a.bin.partial", 7)]


def test_the_sweep_deletes_old_partials_and_sidecars_and_keeps_young_ones(
    cache: ModelCache,
) -> None:
    old = partial(cache, "rel-1/a.bin.partial", 7, DAY + 1)
    sidecar = partial(cache, "rel-1/a.bin.partial.json", 2, DAY + 1)
    young = partial(cache, "rel-2/a.bin.partial", 7, DAY - 60)
    version = cache.version

    swept = cache.sweep_partials(now=NOW)

    assert swept == ["rel-1/a.bin.partial"]
    assert not old.exists() and not sidecar.exists() and young.exists()
    assert (cache.models_dir / "rel-1").is_dir()
    assert cache.version > version


def test_a_partial_behind_a_link_out_of_models_is_never_listed_or_swept(
    cache: ModelCache, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.partial").write_bytes(b"x")
    os.utime(outside / "x.partial", (NOW - 2 * DAY, NOW - 2 * DAY))
    folder = cache.models_dir / "rel-1"
    folder.mkdir(parents=True)
    (folder / "inner").symlink_to(outside, target_is_directory=True)
    (cache.models_dir / "linked").symlink_to(outside, target_is_directory=True)

    assert cache.partials() == []
    assert cache.sweep_partials(now=NOW) == []
    assert (outside / "x.partial").exists()


def test_the_sweep_also_deletes_an_old_sidecar_whose_partial_is_gone(cache: ModelCache) -> None:
    """Review note 6: an orphaned `.partial.json` is swept too; a young one stays."""
    old = partial(cache, "rel-1/a.bin.partial.json", 2, DAY + 1)
    young = partial(cache, "rel-1/b.bin.partial.json", 2, 60)

    cache.sweep_partials(now=NOW)

    assert not old.exists() and young.exists()


def test_report_leaves_out_folders_the_wire_cannot_carry(
    cache: ModelCache, caplog: pytest.LogCaptureFixture
) -> None:
    """M1: a folder name the protocol refuses (a space, '+', a leading dot) is left out of the
    report and counted in one log line, instead of failing every heartbeat and status."""
    put(cache, "rel-1", 100, used_at=1)
    put(cache, "my model (copy)", 50, used_at=2)
    put(cache, "a+b", 50, used_at=3)
    caplog.set_level("INFO")

    first = cache.report()
    second = cache.report()

    assert first == second == {"rel-1": 100}
    left_out = [r for r in caplog.records if r.getMessage() == "disk_models_left_out"]
    assert [r.trishool_fields["count"] for r in left_out] == [2]


def test_report_keeps_only_the_most_recently_used_folders_the_wire_allows(
    cache: ModelCache,
) -> None:
    """M1: more folders than the wire carries: the most recently used ones go, so the message
    always passes the protocol's own check."""
    for n in range(MAX_DISK_MODELS + 2):
        put(cache, f"rel-{n:03d}", 1, used_at=n + 1)

    report = cache.report()

    assert len(report) == MAX_DISK_MODELS
    assert "rel-000" not in report and "rel-001" not in report
    check_body("heartbeat", {"in_flight": 0, "kv_cache_pct": 0, "disk_models": report})


def test_reportable_partials_leave_out_names_the_wire_cannot_carry(cache: ModelCache) -> None:
    """M1: an unfinished download inside an odd folder is left out of the status inventory,
    which would otherwise fail every status that carries it (and so every model load)."""
    put(cache, "rel-1", 1, used_at=1)
    put(cache, "my model (copy)", 1, used_at=2)
    (cache.models_dir / "rel-1" / "a.bin.partial").write_bytes(b"x")
    (cache.models_dir / "my model (copy)" / "b.bin.partial").write_bytes(b"x")

    names = [p.name for p in cache.reportable_partials()]

    assert names == ["rel-1/a.bin.partial"]
    assert len(cache.partials()) == 2


def test_reportable_partials_stop_at_the_wire_limit(cache: ModelCache) -> None:
    put(cache, "rel-1", 1, used_at=1)
    for n in range(MAX_PARTIALS + 1):
        (cache.models_dir / "rel-1" / f"f{n:04d}.bin.partial").write_bytes(b"x")

    assert len(cache.reportable_partials()) == MAX_PARTIALS
