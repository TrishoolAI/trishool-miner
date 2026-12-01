from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.engine import engine_cmd


def test_argv_has_only_allowed_flags_and_no_request_log_flags() -> None:
    argv = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", "max_num_seqs": 256})
    assert argv == [
        "vllm",
        "serve",
        "/weights/rel",
        "--host",
        "0.0.0.0",  # noqa: S104
        "--port",
        "8000",
        "--enable-prompt-tokens-details",
        "--served-model-name",
        "m",
        "--max-num-seqs",
        "256",
    ]


@pytest.mark.parametrize("value", [True, False, None, 0, "false"])
def test_trust_remote_code_never_produces_a_command(value: Any, tmp_path: Path) -> None:
    settings = {"served_model_name": "m", "trust_remote_code": value}
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/weights/rel", settings)
    path = tmp_path / "engine.json"
    path.write_text(json.dumps({"model_dir": "/weights/rel", "settings": settings}))
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.argv_from_file(path)
    start = {"generation": 1, "model_dir": str(tmp_path / "rel"), "settings": settings}
    assert cf.validate_start(start, tmp_path) == "trust_remote_code"


def test_argv_from_file_reads_the_checked_file(tmp_path: Path) -> None:
    path = tmp_path / "engine.json"
    path.write_text(
        json.dumps({"model_dir": "/weights/rel", "settings": {"served_model_name": "m"}})
    )
    assert engine_cmd.argv_from_file(path)[2] == "/weights/rel"
    path.write_text("not json")
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.argv_from_file(path)


def test_validate_start_rejects_bad_generation_dir_and_settings(tmp_path: Path) -> None:
    good = {
        "generation": 1,
        "model_dir": str(tmp_path / "models" / "rel"),
        "settings": {"served_model_name": "m"},
    }
    assert cf.validate_start(good, tmp_path) is None
    assert cf.validate_start({**good, "generation": True}, tmp_path) == "bad_generation"
    assert cf.validate_start({**good, "model_dir": "/etc"}, tmp_path) == "model_dir_outside_data"
    assert cf.validate_start({**good, "settings": {"host": "x"}}, tmp_path) == "bad_settings"
    assert cf.validate_start({**good, "settings": None}, tmp_path) == "bad_settings"


def test_cache_events_are_off_unless_the_release_asks_and_stay_inside_the_box() -> None:
    off = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"})
    assert "--kv-events-config" not in off
    on = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"}, cache_events=True)
    raw = on[on.index("--kv-events-config") + 1]
    config = json.loads(raw)
    assert config["enable_kv_cache_events"] is True
    assert config["endpoint"] == "tcp://*:5557"
    assert config["topic"] == "kv-events"


def test_engine_cmd_imports_stdlib_only() -> None:
    tree = ast.parse(Path(engine_cmd.__file__).read_text())
    modules = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert modules <= {"__future__", "json", "re", "pathlib", "typing"}
