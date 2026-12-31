from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import sys
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from trishool_miner.protocol import signing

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
D_TRAINING = "registry.example/trishool-training@sha256:" + "f" * 64
ORDER_KEY = signing.public_key_text(signing.private_key_from_bytes(bytes(range(32))))


def values(**over: Any) -> dict[str, Any]:
    v: dict[str, Any] = {
        "AGENT_IMAGE": D_AGENT,
        "ENGINE_IMAGE": D_ENGINE,
        "LINE_URL": "wss://line.example/v1/box/connect",
        "LINE_BACKUP_URL": "wss://backup.example/v1/box/connect",
        "CONTROL_PUBKEY": "ctrlkey",
        "SSH_CA_PUBKEYS": ["ssh-ed25519 AAAA ca1", "ssh-ed25519 BBBB ca2"],
        "TRAINING_IMAGE": D_TRAINING,
        "LAUNCHER_ORDER_PUBKEY": ORDER_KEY,
    }
    v.update(over)
    return v


def good_compose() -> dict[str, Any]:
    return rel.build_compose(values())  # type: ignore[no-any-return]


def test_render_fills_placeholders() -> None:
    text = rel.render(values())
    assert "{{" not in text
    assert D_AGENT in text
    assert "ssh-ed25519 AAAA\\nssh-ed25519 BBBB" in text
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
        values(AGENT_IMAGE="trishool-agent:dev", ENGINE_IMAGE="e:dev"),
        allow_tags=True,
    )
    with pytest.raises(rel.ReleaseError):
        rel.render(values(AGENT_IMAGE="x@sha256:abc"), allow_tags=True)


def test_dollar_in_value_is_escaped() -> None:
    assert "a$$b" in rel.render(values(CONTROL_PUBKEY="a$b"))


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
    c["services"]["trishool-agent"]["volumes"].remove("/var/run/dstack.sock:/var/run/dstack.sock")
    with pytest.raises(rel.ReleaseError, match="dstack socket"):
        rel.lint_compose(c)


def test_cpu_variant_has_no_gpu_reservation_and_is_dev_only() -> None:
    v = values(GPU=False)
    c = rel.build_compose(v)
    assert not rel._devices(c["services"]["trishool-agent"])
    with pytest.raises(rel.ReleaseError, match="GPUs"):
        rel.render(v)
    rel.render(
        values(AGENT_IMAGE="a:dev", ENGINE_IMAGE="e:dev", GPU=False),
        allow_tags=True,
    )


def test_the_cpu_engine_may_load_the_kernels_it_compiles_in_tmp() -> None:
    """On CPU, vLLM compiles its kernels into /tmp and loads them; a noexec /tmp (Docker's
    default for tmpfs) makes the engine exit 1 right after the weights load."""
    compose = rel.build_compose(values(GPU=False))

    assert compose["services"]["engine"]["tmpfs"] == ["/tmp:exec"]  # noqa: S108


def test_the_cpu_engine_sizes_its_kv_cache_instead_of_taking_most_of_the_ram() -> None:
    """vLLM on CPU otherwise asks for 92% of the RAM, more than an 8 GB box has free once the
    weights and the compile are in: the engine exits 1 at its memory check. A sealed 8 GB box had
    1.87 GiB left for it, so the size stays under that."""
    cpu = rel.build_compose(values(GPU=False))
    gpu = rel.build_compose(values())

    assert cpu["services"]["engine"]["environment"]["VLLM_CPU_KVCACHE_SPACE"] == "1"
    assert "VLLM_CPU_KVCACHE_SPACE" not in gpu["services"]["engine"]["environment"]


def test_the_cpu_engine_allows_a_slow_first_step_and_the_gpu_engine_keeps_vllm_s_limit() -> None:
    """On a CPU box the first request carries ~150-170 s of warm-up; with TOPLOC on one step passed
    vLLM's 300 s limit and the engine restarted for ever (13 Dec). GPU keeps vLLM's default."""
    cpu = rel.build_compose(values(GPU=False))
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
    keeps the code default (128 from the 27 Dec window; 64 before)."""
    cpu = rel.build_compose(values(GPU=False))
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
    cpu = rel.build_compose(values(GPU=False))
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
    assert json.loads(plain["app_compose"])["pre_launch_script"] == ""
    r = rel.build_release({**dev, "PRELOAD_IMAGES": PRELOAD}, allow_tags=True)
    script = json.loads(r["app_compose"])["pre_launch_script"]
    assert "preload 'a:dev' 'http://10.0.0.1:8446/a.tar' '" + "c" * 64 + "'" in script
    assert "sha256sum -c" in script and "docker load" in script
    assert r["compose_hash"] != plain["compose_hash"]


def test_a_release_carries_no_pre_launch_script() -> None:
    """14 Dec ruling, 23 Dec: no start-up script of ours. The data volume is prepared by the
    data-init step, the boot record is in every proof, and nothing reboots the host."""
    app = json.loads(rel.build_release(values())["app_compose"])

    assert app["pre_launch_script"] == ""  # dstack and the platform read "" as none
    assert "reboot" not in app["docker_compose_file"]


def test_a_dev_preload_script_only_loads_images() -> None:
    script = rel.pre_launch_script(PRELOAD)

    assert "reboot" not in script
    assert "TRISHOOL_QUOTE" not in script and "dstack-util" not in script
    assert "systemd-run" not in script
    assert rel.pre_launch_script(PRELOAD) == rel.pre_launch_script(PRELOAD)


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


# SHA-256 of render(values()) and of its app-compose.json (since the release id is generated and
# SSH key comments are left out, 23 Dec; before it: 121d8ca0… / a1688679…, since training got its
# own outbound network, 15 Dec; before it: 324e51a2… / cddc43cb…, since the launcher and idle
# training joined the sealed compose, 15 Dec; before it: 8b3da78f… / bbb4031b…, since the hardware
# lines left the compose, 14 Dec; before it: 1bf6e4be… / 1548bc4b…, since core dumps off on both
# services, 10 Dec; before it: dc733ba7… / f69a68d4…, since the engine's kernel-log grant for GPU
# XIDs, 8 Dec; e1a205aa… / 79814ef0…, since the 30 s stop grace, 7 Dec).
# r1.json is a sample record with its own compose hash; this path does not touch it.
CURRENT_COMPOSE_SHA256 = "e61be5b89efb9846ab22f9f8cd7904426880c864df75f67d4dcca74a8d53b6c5"
# Release id box-2026.12.23 (the id is in the measured compose).
PINNED_DAY = date(2026, 12, 23)
CURRENT_APP_COMPOSE_HASH = "ca3355408fe46e7f63a32391df0907acb7006066f94e3fe35c3d28fb2a59de6e"


def test_non_confidential_render_is_byte_identical() -> None:
    text = rel.render(values())
    assert hashlib.sha256(text.encode()).hexdigest() == CURRENT_COMPOSE_SHA256
    built = rel.build_release(values(), release_day=PINNED_DAY)
    assert built["compose_hash"] == CURRENT_APP_COMPOSE_HASH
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
        # Present and empty, as the platform's Phala recipe requires (#163): no keys either way.
        assert env["TRISHOOL_SSH_CA_PUBKEYS"] == ""
        assert '"TRISHOOL_SSH_CA_PUBKEYS": ""' in text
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
    vLLM exits with "Failed to infer device type"."""
    compose = good_compose()

    [engine_gpu] = compose["services"]["engine"]["deploy"]["resources"]["reservations"]["devices"]

    assert set(engine_gpu["capabilities"]) >= {"gpu", "compute", "utility"}


def test_the_agent_gets_time_to_drain_and_stops_before_the_engine() -> None:
    """A stop (spot preemption gives about 30 s) drains answers for up to 25 s; Docker's
    default 10 s would kill them, and an engine stopped first would end them."""
    agent = good_compose()["services"]["trishool-agent"]

    assert agent["stop_grace_period"] == "30s"
    assert agent["depends_on"] == {
        "data-init": {"condition": "service_completed_successfully"},
        "engine": {"condition": "service_started"},
    }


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


# No hardware in a compose: the agent detects its GPUs, NVSwitches and
# GPU proof, so one compose serves every machine and nothing in it names the hardware.
HARDWARE_ENV = (
    "TRISHOOL_DECLARED_PROFILE",
    "TRISHOOL_EXPECT_GPUS",
    "TRISHOOL_GPU_PROOF",
    "TRISHOOL_GPU_COUNT",
    "TRISHOOL_NVSWITCH_COUNT",
)


@pytest.mark.parametrize(
    "value",
    [
        {"HARDWARE_PROFILE": "4xB300"},
        {"EXPECT_GPUS": "true"},
        {"GPU_PROOF": "ppcie"},
        {"GPU_COUNT": 4},
        {"NVSWITCH_COUNT": 0},
    ],
    ids=["profile", "expect-gpus", "gpu-proof", "gpu-count", "nvswitch-count"],
)
def test_a_values_file_naming_hardware_is_refused(value: dict[str, Any]) -> None:
    with pytest.raises(rel.ReleaseError, match="the agent detects it"):
        rel.build_compose(values(**value))


@pytest.mark.parametrize("gpu", [True, False], ids=["gpu", "cpu"])
def test_the_rendered_compose_has_no_hardware_line(gpu: bool) -> None:
    rendered = rel.to_yaml(rel.build_compose(values(GPU=gpu)))

    assert not [name for name in HARDWARE_ENV if name in rendered]


def test_every_gpu_machine_gets_the_same_compose_hash() -> None:
    assert (
        rel.build_release(values())["compose_hash"] == rel.build_release(values())["compose_hash"]
    )
    assert "requirements" not in json.loads(rel.build_release(values())["app_compose"])


@pytest.mark.parametrize("name", HARDWARE_ENV)
def test_the_lint_refuses_a_hardware_line(name: str) -> None:
    compose = good_compose()
    compose["services"][rel.AGENT]["environment"][name] = "4"

    with pytest.raises(rel.ReleaseError, match="hardware is detected"):
        rel.lint_compose(compose)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c["services"][rel.AGENT].update(
            devices=["/dev/nvidia-nvswitchctl:/dev/nvidia-nvswitchctl:rw"]
        ),
        lambda c: c["services"][rel.AGENT]["volumes"].append("/usr:/run/dstack-os/usr:ro"),
    ],
    ids=["devices", "os-mount"],
)
def test_no_device_or_host_os_borrow_is_allowed(mutate: Any) -> None:
    compose = good_compose()
    mutate(compose)

    with pytest.raises(rel.ReleaseError):
        rel.lint_compose(compose)


def test_the_confidential_render_passes_the_platforms_phala_ssh_line_check() -> None:
    # #163: the platform's Phala recipe check (admission/phala_recipe.py `_check_env`) wants
    # every `TRISHOOL_SSH_CA_PUBKEYS:` line present and empty; dropping it was refused.
    line = re.compile(r'^\s*"?TRISHOOL_SSH_CA_PUBKEYS"?\s*:\s*"?([^"\n]*)"?\s*$', re.MULTILINE)

    found = line.findall(rel.render(values(CONFIDENTIAL=True, SSH_CA_PUBKEYS=[])))

    assert found == [""]


def test_engine_shm_defaults_to_16gb_and_a_release_can_size_it_for_the_ram_overflow() -> None:
    """vLLM's RAM overflow (engine_cmd kv_offload_gib) keeps its buffer in the engine container's
    own /dev/shm, so the engine's shm_size must exceed it. Not dev only: prod sets it."""
    assert rel.build_compose(values())["services"]["engine"]["shm_size"] == "16gb"
    sized = rel.build_compose(values(ENGINE_SHM_GB="216"))
    assert sized["services"]["engine"]["shm_size"] == "216gb"
    assert "ipc" not in sized["services"]["engine"]


@pytest.mark.parametrize("bad", ["8", "abc", "4097", "-1", "1.5"])
def test_engine_shm_out_of_range_is_refused(bad: str) -> None:
    with pytest.raises(rel.ReleaseError):
        rel.build_compose(values(ENGINE_SHM_GB=bad))


def test_engine_shm_is_for_gpu_boxes_only() -> None:
    with pytest.raises(rel.ReleaseError):
        rel.build_compose(values(GPU=False, ENGINE_SHM_GB="64"))
