"""One-key start: the image carries every setting but the Miner Key (defaults file), staff pick a
second network with TRISHOOL_ENV, and anything set in the environment still wins."""

from __future__ import annotations

from pathlib import Path

import pytest

from trishool_miner.agent.config import AgentConfig, ConfigError, layered_env, read_env_file
from trishool_miner.protocol.signing import to_text

PUB = to_text(b"\x01" * 32)
DEV_PUB = to_text(b"\x02" * 32)
REPO = Path(__file__).resolve().parents[3]
KEY = {"TRISHOOL_MINER_KEY": "trmk_only_this"}


def _defaults(tmp_path: Path, box: str, dev: str | None = None) -> Path:
    (tmp_path / "box.env").write_text(box)
    if dev is not None:
        (tmp_path / "env").mkdir()
        (tmp_path / "env" / "dev.env").write_text(dev)
    return tmp_path


PROD = (
    "# production defaults\n"
    "TRISHOOL_LINE_URL=wss://line.example/v1/box/connect\n"
    f"TRISHOOL_CONTROL_PUBKEY={PUB}\n"
    "\n"
    "TRISHOOL_TEE_MODE=operator\n"
    'TRISHOOL_ENGINE_URL="http://127.0.0.1:8000"\n'
)
DEV = (
    f"TRISHOOL_LINE_URL=wss://line-dev.example/v1/box/connect\nTRISHOOL_CONTROL_PUBKEY={DEV_PUB}\n"
)


def test_env_file_reads_names_values_comments_and_quotes(tmp_path: Path) -> None:
    path = tmp_path / "a.env"
    path.write_text(PROD)
    assert read_env_file(path) == {
        "TRISHOOL_LINE_URL": "wss://line.example/v1/box/connect",
        "TRISHOOL_CONTROL_PUBKEY": PUB,
        "TRISHOOL_TEE_MODE": "operator",
        "TRISHOOL_ENGINE_URL": "http://127.0.0.1:8000",
    }


@pytest.mark.parametrize(
    "line",
    ["TRISHOOL_MINER_KEY=trmk_x", "TRISHOOL_MINER_KEY_FILE=/k", "PATH=/evil", "no equals sign"],
)
def test_env_file_refuses_the_key_other_names_and_junk(tmp_path: Path, line: str) -> None:
    path = tmp_path / "a.env"
    path.write_text(line + "\n")
    with pytest.raises(ConfigError):
        read_env_file(path)


def test_only_the_miner_key_is_needed(tmp_path: Path) -> None:
    cfg = AgentConfig.from_env({**KEY, "TRISHOOL_DEFAULTS_DIR": str(_defaults(tmp_path, PROD))})
    assert cfg.line_url == "wss://line.example/v1/box/connect"
    assert cfg.control_pubkey == PUB
    assert cfg.tee_mode == "operator" and cfg.engine_url == "http://127.0.0.1:8000"
    assert cfg.miner_key == "trmk_only_this"
    assert cfg.redundant_env == ()


def test_trishool_env_picks_the_second_network_and_explicit_values_still_win(
    tmp_path: Path,
) -> None:
    d = str(_defaults(tmp_path, PROD, DEV))
    cfg = AgentConfig.from_env({**KEY, "TRISHOOL_DEFAULTS_DIR": d, "TRISHOOL_ENV": "dev"})
    assert cfg.line_url == "wss://line-dev.example/v1/box/connect" and cfg.control_pubkey == DEV_PUB
    assert cfg.tee_mode == "operator"  # not in dev.env: the image default stays
    cfg = AgentConfig.from_env(
        {
            **KEY,
            "TRISHOOL_DEFAULTS_DIR": d,
            "TRISHOOL_ENV": "dev",
            "TRISHOOL_LINE_URL": "wss://mine.example/v1/box/connect",
        }
    )
    assert cfg.line_url == "wss://mine.example/v1/box/connect"


@pytest.mark.parametrize("name", ["staging", "../box", "Dev", ""])
def test_unknown_or_bad_network_name_stops_the_box(tmp_path: Path, name: str) -> None:
    d = str(_defaults(tmp_path, PROD, DEV))
    env = {**KEY, "TRISHOOL_DEFAULTS_DIR": d, "TRISHOOL_ENV": name}
    if name == "":
        AgentConfig.from_env(env)  # empty = not set
        return
    with pytest.raises(ConfigError, match="TRISHOOL_ENV"):
        AgentConfig.from_env(env)


def test_no_platform_key_in_the_image_says_what_to_do(tmp_path: Path) -> None:
    d = str(_defaults(tmp_path, "TRISHOOL_LINE_URL=wss://line.example/v1/box/connect\n"))
    with pytest.raises(ConfigError, match="TRISHOOL_CONTROL_PUBKEY"):
        AgentConfig.from_env({**KEY, "TRISHOOL_DEFAULTS_DIR": d})


def test_no_defaults_file_keeps_the_old_behaviour(tmp_path: Path) -> None:
    env = {
        **KEY,
        "TRISHOOL_DEFAULTS_DIR": str(tmp_path / "none"),
        "TRISHOOL_LINE_URL": "wss://platform.example/v1/box/connect",
        "TRISHOOL_CONTROL_PUBKEY": PUB,
    }
    assert AgentConfig.from_env(env).tee_mode == "dstack"
    with pytest.raises(ConfigError, match="TRISHOOL_ENV"):
        AgentConfig.from_env({**env, "TRISHOOL_ENV": "dev"})


def test_old_variables_still_work_and_are_named_once(tmp_path: Path) -> None:
    """Running boxes set everything in their compose: it keeps working, and the agent names the
    settings that now come from the image (and the one it never used) so they can be removed."""
    d = str(_defaults(tmp_path, PROD))
    cfg = AgentConfig.from_env(
        {
            **KEY,
            "TRISHOOL_DEFAULTS_DIR": d,
            "TRISHOOL_TEE_MODE": "operator",
            "TRISHOOL_ENGINE_URL": "http://elsewhere:8000",
            "TRISHOOL_DECLARED_PROFILE": "sample-gpu-x1",
        }
    )
    assert cfg.engine_url == "http://elsewhere:8000"
    assert cfg.redundant_env == ("TRISHOOL_DECLARED_PROFILE", "TRISHOOL_TEE_MODE")


def test_layered_env_order(tmp_path: Path) -> None:
    d = _defaults(tmp_path, "TRISHOOL_A=box\nTRISHOOL_B=box\n", "TRISHOOL_B=dev\nTRISHOOL_C=dev\n")
    merged = layered_env({"TRISHOOL_ENV": "dev", "TRISHOOL_C": "env", "OTHER": "x"}, d)
    assert merged["TRISHOOL_A"] == "box"
    assert merged["TRISHOOL_B"] == "dev"
    assert merged["TRISHOOL_C"] == "env"
    assert merged["OTHER"] == "x"


def test_shipped_defaults_files_are_valid() -> None:
    box = read_env_file(REPO / "image" / "defaults" / "box.env")
    dev = read_env_file(REPO / "image" / "defaults" / "env" / "dev.env")
    assert box["TRISHOOL_TEE_MODE"] == "operator"
    assert box["TRISHOOL_ENGINE_URL"] == "http://127.0.0.1:8000"
    assert box["TRISHOOL_WEIGHTS_DIR"] == "/data/models"
    assert dev["TRISHOOL_LINE_URL"].startswith("wss://")
    merged = layered_env({**KEY, "TRISHOOL_ENV": "dev"}, REPO / "image" / "defaults")
    cfg = AgentConfig.from_env(
        {**KEY, "TRISHOOL_ENV": "dev", "TRISHOOL_DEFAULTS_DIR": str(REPO / "image" / "defaults")}
    )
    assert merged["TRISHOOL_LINE_URL"] == cfg.line_url
    assert cfg.confidential and cfg.tee_mode == "operator"


def test_the_binding_fallback_drill_is_off_unless_set(tmp_path: Path) -> None:
    base = {**KEY, "TRISHOOL_DEFAULTS_DIR": str(_defaults(tmp_path, PROD))}
    assert AgentConfig.from_env(base).binding_fallback_drill_after_s == 0.0
    drill = {**base, "TRISHOOL_BINDING_FALLBACK_DRILL_AFTER_S": "2400"}
    assert AgentConfig.from_env(drill).binding_fallback_drill_after_s == 2400.0
