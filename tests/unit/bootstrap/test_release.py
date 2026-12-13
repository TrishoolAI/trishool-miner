from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]


def _load() -> ModuleType:
    path = ROOT / "src" / "trishool_miner" / "bootstrap" / "release.py"
    spec = importlib.util.spec_from_file_location("trishool_miner.bootstrap_release", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rel: Any = _load()

D_AGENT = "registry.example/trishool-agent@sha256:" + "a" * 64
D_ENGINE = "registry.example/trishool-engine@sha256:" + "b" * 64


def values(**over: Any) -> dict[str, Any]:
    v: dict[str, Any] = {
        "AGENT_IMAGE": D_AGENT,
        "ENGINE_IMAGE": D_ENGINE,
        "LINE_URL": "wss://line.example/v1/box/connect",
        "LINE_BACKUP_URL": "wss://backup.example/v1/box/connect",
        "CONTROL_PUBKEY": "ctrlkey",
        "SSH_CA_PUBKEYS": ["ssh-ed25519 AAAA ca1", "ssh-ed25519 BBBB ca2"],
        "BOX_RELEASE_ID": "box-1",
        "HARDWARE_PROFILE": "dev-h100x1",
    }
    v.update(over)
    return v


def good_compose() -> dict[str, Any]:
    return rel.build_compose(values())  # type: ignore[no-any-return]


def test_render_fills_placeholders() -> None:
    text = rel.render(values())
    assert "{{" not in text
    assert D_AGENT in text
    assert "ssh-ed25519 AAAA ca1\\nssh-ed25519 BBBB ca2" in text
    assert "${TRISHOOL_MINER_KEY}" in text
    assert '"ports"' not in text


def test_unreplaced_placeholder_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(rel.ReleaseError, match="missing required"):
        rel.render(values(LINE_URL=""))
    orig = rel.compose_dict

    def with_extra(gpu: bool = True) -> dict[str, Any]:
        c: dict[str, Any] = orig(gpu)
        c["services"]["engine"]["environment"]["X"] = "{{NOPE}}"
        return c

    monkeypatch.setattr(rel, "compose_dict", with_extra)
    with pytest.raises(rel.ReleaseError, match="unreplaced placeholders"):
        rel.render(values())


def test_tag_refused_without_allow_tags() -> None:
    with pytest.raises(rel.ReleaseError, match="digest"):
        rel.render(values(AGENT_IMAGE="trishool-agent:dev"))
    rel.render(
        values(AGENT_IMAGE="trishool-agent:dev", ENGINE_IMAGE="e:dev", EXPECT_GPUS="true"),
        allow_tags=True,
    )
    with pytest.raises(rel.ReleaseError):
        rel.render(values(AGENT_IMAGE="x@sha256:abc"), allow_tags=True)


def test_dollar_in_value_is_escaped() -> None:
    assert "a$$b" in rel.render(values(BOX_RELEASE_ID="a$b"))


def test_good_compose_lints() -> None:
    rel.lint_compose(good_compose())


def test_release_refuses_insecure_line() -> None:
    """A release box cannot accept `enc: none`. The dev flag is what allows that line."""
    compose = good_compose()
    compose["services"]["trishool-agent"]["environment"]["TRISHOOL_ALLOW_INSECURE_LINE"] = "true"
    with pytest.raises(rel.ReleaseError, match="TRISHOOL_ALLOW_INSECURE_LINE"):
        rel.lint_compose(compose)


def _mutations() -> list[tuple[str, Any]]:
    def svc(c: dict[str, Any], n: str = "trishool-agent") -> dict[str, Any]:
        s: dict[str, Any] = c["services"][n]
        return s

    return [
        ("ports", lambda c: svc(c).__setitem__("ports", ["22:22"])),
        ("privileged", lambda c: svc(c).__setitem__("privileged", True)),
        ("cap_add", lambda c: svc(c, "engine").__setitem__("cap_add", ["SYS_ADMIN"])),
        ("network_mode", lambda c: svc(c).__setitem__("network_mode", "host")),
        ("pid", lambda c: svc(c).__setitem__("pid", "host")),
        ("ipc", lambda c: svc(c, "engine").__setitem__("ipc", "host")),
        ("devices", lambda c: svc(c).__setitem__("devices", ["/dev/kvm"])),
        # The engine's kernel-log grant is exact: nothing more, nowhere else.
        ("cap_add", lambda c: svc(c).__setitem__("cap_add", ["SYSLOG"])),
        ("devices", lambda c: svc(c).__setitem__("devices", ["/dev/kmsg:/dev/kmsg:r"])),
        ("cap_add", lambda c: svc(c, "engine").__setitem__("cap_add", ["SYSLOG", "SYS_ADMIN"])),
        ("devices", lambda c: svc(c, "engine").__setitem__("devices", ["/dev/kmsg:/dev/kmsg:rw"])),
        ("devices", lambda c: svc(c, "engine").__setitem__("devices", ["/dev/mem:/dev/kmsg:r"])),
        ("privileged", lambda c: svc(c, "engine").__setitem__("privileged", None)),
        ("exactly", lambda c: c["services"].__setitem__("sshd", copy.deepcopy(svc(c)))),
        ("exactly", lambda c: c["services"].pop("engine")),
        ("digest", lambda c: svc(c).__setitem__("image", "agent:latest")),
        ("volumes other", lambda c: svc(c)["volumes"].append("/home:/host")),
        ("volumes other", lambda c: svc(c)["volumes"].append("/var/run/docker.sock:/d.sock")),
        ("'ssh'", lambda c: svc(c).__setitem__("image", "x/openssh@sha256:" + "c" * 64)),
        ("'ssh'", lambda c: svc(c).__setitem__("command", ["sshd", "-D"])),
        ("allow-list", lambda c: svc(c).__setitem__("sysctl_x", 1)),
        ("must be internal", lambda c: c["networks"]["box"].__setitem__("internal", False)),
        ("engine must be on network", lambda c: svc(c, "engine")["networks"].append("egress")),
        (
            "device reservation",
            lambda c: svc(c)["deploy"]["resources"]["reservations"]["devices"].append(
                {"driver": "other", "capabilities": ["gpu"]}
            ),
        ),
        ("MINER_KEY", lambda c: svc(c)["environment"].__setitem__("TRISHOOL_MINER_KEY", "plain")),
        ("TEE_MODE", lambda c: svc(c)["environment"].__setitem__("TRISHOOL_TEE_MODE", "fake")),
        (
            "INSECURE",
            lambda c: svc(c)["environment"].__setitem__("TRISHOOL_ALLOW_INSECURE_LINE", "true"),
        ),
    ]


@pytest.mark.parametrize(("needle", "mutate"), _mutations())
def test_sealed_box_violation_caught(needle: str, mutate: Any) -> None:
    c = good_compose()
    mutate(c)
    with pytest.raises(rel.ReleaseError, match=needle):
        rel.lint_compose(c)


def test_engine_weights_mount_is_read_only_subpath_of_data_volume() -> None:
    engine = good_compose()["services"]["engine"]
    assert engine["volumes"] == [
        "trishool-data:/data",
        {
            "type": "volume",
            "source": "trishool-data",
            "target": "/weights",
            "read_only": True,
            "volume": {"subpath": "models"},
        },
    ]
    assert "ports" not in engine and engine["networks"] == ["box"]


@pytest.mark.parametrize(
    ("needle", "mutate"),
    [
        ("weights read-only", lambda e: e["volumes"].pop()),
        ("weights read-only", lambda e: e["volumes"][1].__setitem__("read_only", False)),
        ("weights read-only", lambda e: e["volumes"][1]["volume"].__setitem__("subpath", ".")),
        ("weights read-only", lambda e: e["volumes"][1].__setitem__("target", "/models")),
        ("forbidden key 'ports'", lambda e: e.__setitem__("ports", ["8000:8000"])),
    ],
)
def test_engine_weights_and_ports_lint(needle: str, mutate: Any) -> None:
    c = good_compose()
    mutate(c["services"]["engine"])
    with pytest.raises(rel.ReleaseError, match=needle):
        rel.lint_compose(c)


def test_weights_mount_only_allowed_on_engine() -> None:
    c = good_compose()
    c["services"]["trishool-agent"]["volumes"].append(copy.deepcopy(rel.WEIGHTS_MOUNT))
    with pytest.raises(rel.ReleaseError, match="volumes other"):
        rel.lint_compose(c)


def test_dstack_socket_not_on_engine_and_required_on_agent() -> None:
    c = good_compose()
    c["services"]["engine"]["volumes"].append("/var/run/dstack.sock:/var/run/dstack.sock")
    with pytest.raises(rel.ReleaseError, match="trishool-agent only"):
        rel.lint_compose(c)
    c = good_compose()
    c["services"]["trishool-agent"]["volumes"].pop()
    with pytest.raises(rel.ReleaseError, match="dstack socket"):
        rel.lint_compose(c)


def test_cpu_variant_has_no_gpu_reservation_and_is_dev_only() -> None:
    v = values(GPU=False, EXPECT_GPUS="false")
    c = rel.build_compose(v)
    assert not rel._devices(c["services"]["trishool-agent"])
    with pytest.raises(rel.ReleaseError, match="GPUs"):
        rel.render(v)
    rel.render(
        values(AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev", GPU=False, EXPECT_GPUS="false"),
        allow_tags=True,
    )


def test_the_cpu_engine_may_load_the_kernels_it_compiles_in_tmp() -> None:
    """On CPU, vLLM compiles its kernels into /tmp and loads them; a noexec /tmp (Docker's
    default for tmpfs) makes the engine exit 1 right after the weights load."""
    compose = rel.build_compose(values(GPU=False, EXPECT_GPUS="false"))

    assert compose["services"]["engine"]["tmpfs"] == ["/tmp:exec"]  # noqa: S108


def test_the_cpu_engine_sizes_its_kv_cache_instead_of_taking_most_of_the_ram() -> None:
    """vLLM on CPU otherwise asks for 92% of the RAM, more than an 8 GB box has free once the
    weights and the compile are in: the engine exits 1 at its memory check. A sealed 8 GB box had
    1.87 GiB left for it, so the size stays under that."""
    cpu = rel.build_compose(values(GPU=False, EXPECT_GPUS="false"))
    gpu = rel.build_compose(values())

    assert cpu["services"]["engine"]["environment"]["VLLM_CPU_KVCACHE_SPACE"] == "1"
    assert "VLLM_CPU_KVCACHE_SPACE" not in gpu["services"]["engine"]["environment"]


def test_the_cpu_engine_allows_a_slow_first_step_and_the_gpu_engine_keeps_vllm_s_limit() -> None:
    """On a CPU box the first request carries ~150-170 s of warm-up; with TOPLOC on one step passed
    vLLM's 300 s limit and the engine restarted for ever (13 Dec). GPU keeps vLLM's default."""
    cpu = rel.build_compose(values(GPU=False, EXPECT_GPUS="false"))
    gpu = rel.build_compose(values())

    assert cpu["services"]["engine"]["environment"]["VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS"] == "1800"
    assert "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS" not in gpu["services"]["engine"]["environment"]
    assert (
        cpu["services"]["trishool-agent"]["environment"]["TRISHOOL_ENGINE_NO_PROGRESS_S"] == "1800"
    )
    assert "TRISHOOL_ENGINE_NO_PROGRESS_S" not in gpu["services"]["trishool-agent"]["environment"]


def test_a_cpu_box_takes_a_small_in_flight_limit_and_a_gpu_box_keeps_the_default() -> None:
    """The engine warm-up burst is `max_in_flight` wide. On a 4-vCPU Phala CPU box the default 64
    held the engine ~7 min after Live: Serving but not routable (13 Dec, #171). CPU gets 4; GPU
    keeps the code default (64)."""
    cpu = rel.build_compose(values(GPU=False, EXPECT_GPUS="false"))
    gpu = rel.build_compose(values())

    assert cpu["services"]["trishool-agent"]["environment"]["TRISHOOL_MAX_IN_FLIGHT"] == "4"
    assert "TRISHOOL_MAX_IN_FLIGHT" not in gpu["services"]["trishool-agent"]["environment"]


def test_the_cpu_template_carries_the_small_in_flight_limit() -> None:
    cpu = rel.render_template(False)
    gpu = rel.render_template(True)

    assert '"TRISHOOL_MAX_IN_FLIGHT": "4"' in cpu
    assert "TRISHOOL_MAX_IN_FLIGHT" not in gpu


def test_the_cpu_engine_runs_eager_and_the_gpu_engine_keeps_compile() -> None:
    """vLLM's compile step stalled the CPU engine inside a sealed VM until its worker died
    (12 Dec); eager served in under two minutes. GPU keeps compile."""
    cpu = rel.build_compose(values(GPU=False, EXPECT_GPUS="false"))
    gpu = rel.build_compose(values())

    assert cpu["services"]["engine"]["environment"]["TRISHOOL_ENGINE_EAGER"] == "1"
    assert "TRISHOOL_ENGINE_EAGER" not in gpu["services"]["engine"]["environment"]


def test_the_gpu_engine_keeps_a_noexec_tmp() -> None:
    compose = rel.build_compose(values())

    assert compose["services"]["engine"]["tmpfs"] == ["/tmp"]  # noqa: S108
    assert compose["services"]["trishool-agent"]["tmpfs"] == ["/tmp"]  # noqa: S108


def test_compose_hash_deterministic_and_sensitive() -> None:
    a = rel.build_release(values())
    b = rel.build_release(values())
    assert a["compose_hash"] == b["compose_hash"]
    assert a["app_compose"] == b["app_compose"]
    for key, new in [
        ("LINE_URL", "wss://other.example/x"),
        ("CONTROL_PUBKEY", "otherkey"),
        ("BOX_RELEASE_ID", "box-2"),
        ("AGENT_IMAGE", "r/a@sha256:" + "d" * 64),
        ("SSH_CA_PUBKEYS", ["ssh-ed25519 CCCC ca3"]),
        ("LINE_BACKUP_URL", ""),
    ]:
        assert rel.build_release(values(**{key: new}))["compose_hash"] != a["compose_hash"], key


def test_compose_hash_independent_of_miner_key(monkeypatch: pytest.MonkeyPatch) -> None:
    base = rel.build_release(values())["compose_hash"]
    monkeypatch.setenv("TRISHOOL_MINER_KEY", "secret-one")
    one = rel.build_release(values())["compose_hash"]
    monkeypatch.setenv("TRISHOOL_MINER_KEY", "secret-two")
    two = rel.build_release(values(TRISHOOL_MINER_KEY="secret-three"))["compose_hash"]
    assert base == one == two
    assert "secret" not in rel.build_release(values())["docker_compose"]


def test_app_compose_fields_and_hash_is_sha256_of_bytes() -> None:
    import hashlib

    r = rel.build_release(values())
    app = json.loads(r["app_compose"])
    assert app["runner"] == "docker-compose"
    assert app["allowed_envs"] == ["TRISHOOL_MINER_KEY"]
    assert app["gateway_enabled"] is False
    assert app["public_logs"] is False
    assert app["public_sysinfo"] is False
    assert app["docker_compose_file"] == r["docker_compose"]
    assert r["compose_hash"] == hashlib.sha256(r["app_compose"]).hexdigest()
    assert (
        r["app_compose"]
        == json.dumps(app, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    )


@pytest.mark.parametrize(
    ("provider", "kms", "local"),
    [("kms", True, False), ("local", False, True), ("tpm", False, False)],
)
def test_key_provider_written_explicitly(provider: str, kms: bool, local: bool) -> None:
    app = json.loads(rel.build_release(values(KEY_PROVIDER=provider))["app_compose"])
    assert app["key_provider"] == provider
    assert app["kms_enabled"] is kms
    assert app["local_key_provider_enabled"] is local


def test_unknown_key_provider_refused() -> None:
    with pytest.raises(rel.ReleaseError, match="KEY_PROVIDER"):
        rel.build_release(values(KEY_PROVIDER="none"))


def test_dev_miner_key_is_dev_only() -> None:
    with pytest.raises(rel.ReleaseError, match="dev only"):
        rel.build_release(values(DEV_MINER_KEY="dev-key"))
    dev = values(
        AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev", KEY_PROVIDER="tpm", DEV_MINER_KEY="dev$key"
    )
    r = rel.build_release(dev, allow_tags=True)
    agent_env = rel.build_compose(dev, allow_tags=True)["services"]["trishool-agent"]["environment"]
    assert agent_env["TRISHOOL_MINER_KEY"] == "dev$$key"
    app = json.loads(r["app_compose"])
    assert app["allowed_envs"] == []
    assert r["record"]["dev_miner_key"] is True
    compose = rel.build_compose(values())
    with pytest.raises(rel.ReleaseError, match="literal"):
        compose["services"]["trishool-agent"]["environment"]["TRISHOOL_MINER_KEY"] = "x"
        rel.lint_compose(compose, allow_tags=True)


PRELOAD = [{"image": "a:dev", "url": "http://10.0.0.1:8446/a.tar", "sha256": "c" * 64}]


def test_preload_images_dev_only_and_measured() -> None:
    with pytest.raises(rel.ReleaseError, match="dev only"):
        rel.build_release(values(PRELOAD_IMAGES=PRELOAD))
    dev = values(AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev")
    plain = rel.build_release(dev, allow_tags=True)
    assert "preload" not in json.loads(plain["app_compose"])["pre_launch_script"]
    r = rel.build_release({**dev, "PRELOAD_IMAGES": PRELOAD}, allow_tags=True)
    script = json.loads(r["app_compose"])["pre_launch_script"]
    assert "preload 'a:dev' 'http://10.0.0.1:8446/a.tar' '" + "c" * 64 + "'" in script
    assert "sha256sum -c" in script and "docker load" in script
    assert r["compose_hash"] != plain["compose_hash"]


def test_pre_launch_script_always_has_reboot_helper() -> None:
    plain = rel.build_release(values())
    for r in (plain, rel.build_release(values(PRELOAD_IMAGES=PRELOAD), True)):
        script = json.loads(r["app_compose"])["pre_launch_script"]
        assert 'mkdir -p "$wm/models"' in script
        assert 'chown 10001:10001 "$wm" "$wm/models"' in script
        assert "systemd-run --unit=trishool-reboot-helper --collect" in script
        assert "dstack_trishool-data" in script
        assert ".trishool/reboot-request" in script
        assert "systemctl reboot --force || reboot -f" in script
    assert "preload" not in json.loads(plain["app_compose"])["pre_launch_script"]
    assert rel.pre_launch_script([]) == rel.pre_launch_script([])


def test_reboot_after_s_is_dev_only_and_reaches_agent_env() -> None:
    with pytest.raises(rel.ReleaseError, match="dev only"):
        rel.build_release(values(REBOOT_AFTER_S="180"))
    dev = values(
        AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev", RESTART_AFTER_S="60", REBOOT_AFTER_S="180"
    )
    env = rel.build_compose(dev, allow_tags=True)["services"]["trishool-agent"]["environment"]
    assert (env["TRISHOOL_RESTART_AFTER_S"], env["TRISHOOL_REBOOT_AFTER_S"]) == ("60", "180")
    record = rel.build_release(dev, allow_tags=True)["record"]
    assert (record["restart_after_s"], record["reboot_after_s"]) == ("60", "180")
    with pytest.raises(rel.ReleaseError, match="number"):
        rel.build_release({**dev, "REBOOT_AFTER_S": "soon"}, allow_tags=True)
    compose = rel.build_compose(values())
    compose["services"]["trishool-agent"]["environment"]["TRISHOOL_REBOOT_AFTER_S"] = "1"
    with pytest.raises(rel.ReleaseError, match="dev only"):
        rel.lint_compose(compose)


@pytest.mark.parametrize(
    "entry",
    [
        {"image": "a:dev", "url": "http://x/a.tar'; rm -rf /", "sha256": "c" * 64},
        {"image": "a:dev", "url": "http://x/a.tar", "sha256": "C" * 64},
        {"image": "A B", "url": "http://x/a.tar", "sha256": "c" * 64},
        {"image": "a:dev", "url": "http://x/a.tar"},
    ],
)
def test_preload_images_rejects_bad_entries(entry: dict[str, str]) -> None:
    dev = values(AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev", PRELOAD_IMAGES=[entry])
    with pytest.raises(rel.ReleaseError, match="PRELOAD_IMAGES"):
        rel.build_release(dev, allow_tags=True)


def test_cli_writes_outputs(tmp_path: Path) -> None:
    vf = tmp_path / "v.json"
    vf.write_text(json.dumps(values()))
    out = tmp_path / "out"
    assert rel.main(["render", "--values", str(vf), "--out", str(out)]) == 0
    chash = (out / "compose-hash.txt").read_text().strip()
    assert json.loads((out / "release.json").read_text())["compose_hash"] == chash
    assert (out / "docker-compose.yml").exists() and (out / "app-compose.json").exists()
    vf.write_text(json.dumps(values(AGENT_IMAGE="a:dev")))
    assert rel.main(["render", "--values", str(vf), "--out", str(out)]) == 1


def test_committed_templates_in_sync() -> None:
    d = ROOT / "image" / "compose"
    assert (d / "docker-compose.template.yml").read_text() == rel.render_template(True)
    assert (d / "docker-compose.cpu.template.yml").read_text() == rel.render_template(False)


# SHA-256 of render(values()) and of its app-compose.json (since core dumps off on both services,
# 10 Dec; before it: dc733ba7… / f69a68d4…, since the engine's kernel-log grant for GPU XIDs,
# 8 Dec; e1a205aa… / 79814ef0…, since the 30 s stop grace, 7 Dec).
# r1's compose hash stays 71ad2975… because this path is unchanged and r1.json is not rewritten.
CURRENT_COMPOSE_SHA256 = "1bf6e4beb49f2a9aa71fbb72cf17069449dc4d996f8d4f0e8a3d9d950e44ac99"
CURRENT_APP_COMPOSE_HASH = "1548bc4bbcf8fde7c39d3336547df0c75568aaa733c2b6fe2455f223b245f508"


def test_non_confidential_render_is_byte_identical() -> None:
    text = rel.render(values())
    assert hashlib.sha256(text.encode()).hexdigest() == CURRENT_COMPOSE_SHA256
    assert rel.build_release(values())["compose_hash"] == CURRENT_APP_COMPOSE_HASH
    assert rel.render(values(CONFIDENTIAL=False)) == text
    assert "TRISHOOL_CONFIDENTIAL" not in text and "TRISHOOL_ENGINE_LOG" not in text
    assert "TRISHOOL_SSH_CA_PUBKEYS" in text


def test_confidential_release_without_ssh_builds_and_lints() -> None:
    cases: list[dict[str, Any]] = [
        values(CONFIDENTIAL=True, SSH_CA_PUBKEYS=[]),
        values(CONFIDENTIAL=True, SSH_CA_PUBKEYS=""),
        values(CONFIDENTIAL=True, SSH_CA_PUBKEYS=None),
    ]
    omitted = values(CONFIDENTIAL=True)
    del omitted["SSH_CA_PUBKEYS"]
    cases.append(omitted)
    for raw in cases:
        compose = rel.build_compose(raw)
        rel.lint_compose(compose)
        text = rel.render(raw)
        env = compose["services"]["trishool-agent"]["environment"]
        assert env["TRISHOOL_CONFIDENTIAL"] == "true"
        assert "TRISHOOL_SSH_CA_PUBKEYS" not in env and "TRISHOOL_SSH_CA_PUBKEYS" not in text
        assert compose["services"]["engine"]["environment"]["TRISHOOL_ENGINE_LOG"] == "memory"
        assert '"TRISHOOL_ENGINE_LOG": "memory"' in text


def test_confidential_release_with_ssh_key_is_refused() -> None:
    with pytest.raises(rel.ReleaseError, match="SSH CA"):
        rel.render(values(CONFIDENTIAL=True))
    one = rel.build_compose(values(CONFIDENTIAL=True, SSH_CA_PUBKEYS="ssh-ed25519 AAAA only"))
    with pytest.raises(rel.ReleaseError, match="SSH CA"):
        rel.lint_compose(one)
    several = rel.build_compose(values(CONFIDENTIAL=True))
    with pytest.raises(rel.ReleaseError, match="SSH CA"):
        rel.lint_compose(several)


def test_dev_values_render_with_tags() -> None:
    for name in ("values.dev.json", "values.dev-cpu.json"):
        v = json.loads((ROOT / "image" / name).read_text())
        rel.render(v, allow_tags=True)


def test_the_engine_gets_the_cuda_driver_and_nvml() -> None:
    """Without `compute` and `utility` the NVIDIA toolkit mounts neither libcuda nor NVML and
    vLLM exits with "Failed to infer device type" (found on the 6 Dec H100 test)."""
    compose = good_compose()

    [engine_gpu] = compose["services"]["engine"]["deploy"]["resources"]["reservations"]["devices"]

    assert set(engine_gpu["capabilities"]) >= {"gpu", "compute", "utility"}


def test_the_agent_gets_time_to_drain_and_stops_before_the_engine() -> None:
    """A stop (spot preemption gives about 30 s) drains answers for up to 25 s; Docker's
    default 10 s would kill them, and an engine stopped first would end them."""
    agent = good_compose()["services"]["trishool-agent"]

    assert agent["stop_grace_period"] == "30s"
    assert agent["depends_on"] == ["engine"]


def test_the_engine_may_read_the_kernel_log_and_nothing_more() -> None:
    """GPU XIDs: dstack's kernel restricts /dev/kmsg to CAP_SYSLOG; only the root engine gets it."""
    engine = rel.compose_dict(gpu=True)["services"]["engine"]
    agent = rel.compose_dict(gpu=True)["services"]["trishool-agent"]

    assert (engine["cap_add"], engine["devices"]) == (["SYSLOG"], ["/dev/kmsg:/dev/kmsg:r"])
    assert "cap_add" not in agent and "devices" not in agent
    assert agent["cap_drop"] == ["ALL"]
    rel.lint_compose(good_compose())


@pytest.mark.parametrize("service", ["trishool-agent", "engine"])
@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("ulimits"),
        lambda s: s.update(ulimits={"core": 1}),
        lambda s: s.update(ulimits={"core": {"soft": 0, "hard": -1}}),
    ],
)
def test_a_service_that_may_write_a_core_dump_is_refused(service: str, mutate: Any) -> None:
    """Both processes hold prompts in memory (review of #78): no core file, soft and hard."""
    c = good_compose()
    mutate(c["services"][service])

    with pytest.raises(rel.ReleaseError, match="core dumps"):
        rel.lint_compose(c)


# PPCIe (operator, 9 Dec 2026: "yes Borrow from OS"): the agent borrows the dstack OS's own
# nvattest and NSCQ, read-only, plus the NVSwitch devices, only when GPU_PROOF=ppcie and the box
# type has NVSwitches. How many GPUs and NVSwitches comes from the release, never from code.


def switch_devices(count: int) -> list[str]:
    return [
        "/dev/nvidia-nvswitchctl:/dev/nvidia-nvswitchctl:rw",
        *(f"/dev/nvidia-nvswitch{n}:/dev/nvidia-nvswitch{n}:rw" for n in range(count)),
    ]


def ppcie_values(gpus: Any = 8, switches: Any = 4, **over: Any) -> dict[str, Any]:
    return values(GPU_PROOF="ppcie", GPU_COUNT=gpus, NVSWITCH_COUNT=switches, **over)


def ppcie_agent(gpus: int = 8, switches: int = 4) -> dict[str, Any]:
    return rel.build_compose(ppcie_values(gpus, switches))["services"][rel.AGENT]  # type: ignore[no-any-return]


def test_a_boot_record_release_borrows_nothing_from_the_os() -> None:
    release = rel.build_release(values())
    agent = rel.build_compose(values())["services"][rel.AGENT]

    assert "devices" not in agent
    assert rel.HOST_OS_MOUNT not in agent["volumes"]
    assert "TRISHOOL_GPU_PROOF" not in agent["environment"]
    assert "requirements" not in json.loads(release["app_compose"])


@pytest.mark.parametrize(("gpus", "switches"), [(8, 4), (4, 2), (8, 6), (16, 12)])
def test_a_ppcie_release_renders_its_counts_and_exactly_that_many_nvswitches(
    gpus: int, switches: int
) -> None:
    agent = ppcie_agent(gpus, switches)

    assert agent["devices"] == switch_devices(switches)
    assert agent["volumes"][-1] == rel.HOST_OS_MOUNT == "/usr:/run/dstack-os/usr:ro"
    assert agent["environment"]["TRISHOOL_GPU_PROOF"] == "ppcie"
    assert agent["environment"]["TRISHOOL_GPU_COUNT"] == str(gpus)
    assert agent["environment"]["TRISHOOL_NVSWITCH_COUNT"] == str(switches)
    rel.lint_compose(rel.build_compose(ppcie_values(gpus, switches)))


def test_a_ppcie_release_without_nvswitches_borrows_nothing_from_the_os() -> None:
    agent = ppcie_agent(4, 0)

    assert "devices" not in agent
    assert rel.HOST_OS_MOUNT not in agent["volumes"]
    assert agent["environment"]["TRISHOOL_NVSWITCH_COUNT"] == "0"
    rel.lint_compose(rel.build_compose(ppcie_values(4, 0)))


def test_a_ppcie_release_pins_dstacks_gpu_policy_and_records_its_counts() -> None:
    release = rel.build_release(ppcie_values(HARDWARE_PROFILE="8xH200"))

    assert json.loads(release["app_compose"])["requirements"] == {
        "gpu_policy": {"attest_gpu": False}
    }
    assert {k: release["record"][k] for k in ("gpu_proof", "gpu_count", "nvswitch_count")} == {
        "gpu_proof": "ppcie",
        "gpu_count": 8,
        "nvswitch_count": 4,
    }


@pytest.mark.parametrize(
    "bad",
    [
        values(GPU_PROOF="none"),
        values(GPU_PROOF="ppcie"),
        ppcie_values(gpus=None),
        ppcie_values(switches=None),
        ppcie_values(gpus=0),
        ppcie_values(gpus=17),
        ppcie_values(switches=-1),
        ppcie_values(switches=17),
        ppcie_values(gpus="8"),
        ppcie_values(gpus=True),
        values(GPU_COUNT=8),
        values(NVSWITCH_COUNT=4),
    ],
    ids=[
        "unknown-proof",
        "no-counts",
        "no-gpu-count",
        "no-switch-count",
        "zero-gpus",
        "too-many-gpus",
        "negative-switches",
        "too-many-switches",
        "text-count",
        "bool-count",
        "gpu-count-without-ppcie",
        "switch-count-without-ppcie",
    ],
)
def test_a_gpu_proof_without_sane_counts_is_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(rel.ReleaseError):
        rel.build_compose(bad)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["services"][rel.AGENT].update(devices=switch_devices(4)),
        lambda c: c["services"][rel.AGENT]["volumes"].append(rel.HOST_OS_MOUNT),
    ],
    ids=["devices", "os-mount"],
)
def test_the_os_borrow_is_refused_without_ppcie(mutate: Any) -> None:
    compose = good_compose()
    mutate(compose)

    with pytest.raises(rel.ReleaseError):
        rel.lint_compose(compose)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["services"][rel.AGENT]["devices"].append("/dev/sda:/dev/sda:rw"),
        lambda c: c["services"][rel.AGENT]["devices"].append(switch_devices(5)[-1]),
        lambda c: c["services"][rel.AGENT]["devices"].pop(),
        lambda c: c["services"][rel.AGENT]["environment"].update(TRISHOOL_NVSWITCH_COUNT="5"),
        lambda c: c["services"][rel.AGENT]["environment"].update(TRISHOOL_NVSWITCH_COUNT="0"),
        lambda c: c["services"][rel.AGENT]["environment"].update(TRISHOOL_GPU_COUNT="0"),
        lambda c: c["services"][rel.AGENT]["environment"].pop("TRISHOOL_GPU_COUNT"),
        lambda c: c["services"][rel.AGENT]["volumes"].__setitem__(-1, "/usr:/run/dstack-os/usr"),
        lambda c: c["services"][rel.AGENT]["volumes"].append("/etc:/run/dstack-os/etc:ro"),
        lambda c: c["services"][rel.ENGINE]["volumes"].append(rel.HOST_OS_MOUNT),
    ],
    ids=[
        "other-device",
        "an-extra-switch",
        "a-missing-switch",
        "count-says-more",
        "count-says-none",
        "no-gpus",
        "gpu-count-gone",
        "writable-os",
        "other-host-path",
        "engine-mount",
    ],
)
def test_a_ppcie_release_borrows_exactly_what_its_counts_render(mutate: Any) -> None:
    compose = rel.build_compose(ppcie_values())
    mutate(compose)

    with pytest.raises(rel.ReleaseError):
        rel.lint_compose(compose)
