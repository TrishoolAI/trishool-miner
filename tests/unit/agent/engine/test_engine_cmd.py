from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import controlfile as cf
from trishool_miner.agent.engine import engine_cmd


def test_argv_has_only_allowed_flags_and_request_logging_forced_off() -> None:
    """The engine runs at INFO, so request logging and the HTTP access log are switched off
    explicitly (vLLM 0.35: `enable_log_requests` is BooleanOptionalAction, and output logging
    needs request logging). Serving stats stay on: they feed the metrics the router needs."""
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
        "--limit-mm-per-prompt",
        '{"video":0,"audio":0}',
        "--allowed-media-domains",
        "media.invalid",
        "--no-enable-log-requests",
        "--disable-uvicorn-access-log",
    ]


@pytest.mark.parametrize(
    "setting",
    [
        {"enable_log_requests": True},
        {"enable_log_requests": False},
        {"enable_log_outputs": True},
        {"enable_log_deltas": True},
        {"max_log_len": 100},
        {"disable_log_stats": False},
        {"log_error_stack": True},
        {"uvicorn_log_level": "debug"},
        {"disable_uvicorn_access_log": False},
        {"disable_access_log_for_endpoints": "/health"},
        {"otlp_traces_endpoint": "http://collector:4317"},
        {"collect_detailed_traces": "all"},
        {"enable_lora": True},
        {"enable_logging_iteration_details": True},
        {"enable_mfu_metrics": True},
        {"cudagraph_metrics": True},
    ],
)
def test_a_setting_about_engine_logging_is_refused(setting: dict[str, Any]) -> None:
    """Fail closed: no release can turn request, output or access logging back on, or add
    per-request detail to the stats (LoRA adapter names as metric labels, tracing, iteration
    logs; privacy review of vLLM 0.35, 11 Dec)."""
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", **setting})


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


def test_image_limits_become_compact_json_flags() -> None:
    argv = engine_cmd.build_argv(
        "/weights/rel",
        {
            "served_model_name": "m",
            "max_model_len": 4096,
            "limit_mm_per_prompt": 4,
            "max_pixels": 100352,
        },
    )
    assert argv[argv.index("--max-model-len") + 1] == "4096"
    assert argv[argv.index("--limit-mm-per-prompt") + 1] == '{"image":4,"video":0,"audio":0}'
    assert argv[argv.index("--mm-processor-kwargs") + 1] == '{"max_pixels":100352}'


def test_text_only_settings_omit_image_flags() -> None:
    argv = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", "max_model_len": 128})
    assert "--max-model-len" in argv
    assert argv[argv.index("--limit-mm-per-prompt") + 1] == '{"video":0,"audio":0}'
    assert "--mm-processor-kwargs" not in argv


def test_one_image_limit_omits_the_other_flag() -> None:
    images = engine_cmd.build_argv(
        "/weights/rel", {"served_model_name": "m", "limit_mm_per_prompt": 1}
    )
    pixels = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", "max_pixels": 784})
    assert "--mm-processor-kwargs" not in images
    assert images[images.index("--limit-mm-per-prompt") + 1] == '{"image":1,"video":0,"audio":0}'
    assert pixels[pixels.index("--limit-mm-per-prompt") + 1] == '{"video":0,"audio":0}'
    assert pixels[pixels.index("--mm-processor-kwargs") + 1] == '{"max_pixels":784}'


@pytest.mark.parametrize(
    "settings",
    [
        {"limit_mm_per_prompt": 0},
        {"limit_mm_per_prompt": 65},
        {"limit_mm_per_prompt": True},
        {"limit_mm_per_prompt": "4"},
        {"limit_mm_per_prompt": {"image": 4}},
        {"limit_mm_per_prompt": {"image": 4, "video": 1}},
        {"max_pixels": 783},
        {"max_pixels": 67_108_865},
        {"max_pixels": False},
        {"max_pixels": "784"},
        {"max_pixels": {"max_pixels": 784}},
        {"mm_processor_kwargs": {"max_pixels": 784}},
    ],
)
def test_image_limits_outside_the_allow_list_are_refused(settings: dict[str, Any]) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/weights/rel", {"served_model_name": "m", **settings})


def test_image_limit_edges_are_accepted() -> None:
    low = engine_cmd.build_argv(
        "/weights/rel",
        {"served_model_name": "m", "limit_mm_per_prompt": 1, "max_pixels": 784},
    )
    high = engine_cmd.build_argv(
        "/weights/rel",
        {"served_model_name": "m", "limit_mm_per_prompt": 64, "max_pixels": 67_108_864},
    )
    assert low[low.index("--limit-mm-per-prompt") + 1] == '{"image":1,"video":0,"audio":0}'
    assert low[low.index("--mm-processor-kwargs") + 1] == '{"max_pixels":784}'
    assert high[high.index("--limit-mm-per-prompt") + 1] == '{"image":64,"video":0,"audio":0}'
    assert high[high.index("--mm-processor-kwargs") + 1] == '{"max_pixels":67108864}'


def test_eager_is_off_unless_the_box_asks() -> None:
    """A CPU box runs eager: vLLM's compile step stalled the engine inside a sealed CPU VM."""
    off = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"})
    on = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"}, eager=True)

    assert "--enforce-eager" not in off
    assert on.count("--enforce-eager") == 1


def test_cache_events_are_off_unless_the_release_asks_and_stay_inside_the_box() -> None:
    off = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"})
    assert "--kv-events-config" not in off
    on = engine_cmd.build_argv("/weights/rel", {"served_model_name": "m"}, cache_events=True)
    raw = on[on.index("--kv-events-config") + 1]
    config = json.loads(raw)
    assert config["enable_kv_cache_events"] is True
    assert config["endpoint"] == "tcp://*:5557"
    assert config["topic"] == "kv-events"


def test_a_loopback_box_listens_on_127_0_0_1_only() -> None:
    """The one-container (non-TEE) box runs agent and engine in one container: nothing outside
    it, not even another container on the host's bridge network, may reach vLLM's API or its
    cache events."""
    argv = engine_cmd.build_argv(
        "/weights/rel", {"served_model_name": "m"}, cache_events=True, loopback=True
    )

    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert json.loads(argv[argv.index("--kv-events-config") + 1])["endpoint"] == (
        "tcp://127.0.0.1:5557"
    )
    assert "0.0.0.0" not in " ".join(argv)  # noqa: S104


def test_a_loopback_engine_file_keeps_loopback(tmp_path: Path) -> None:
    engine_file = tmp_path / "engine.json"
    engine_file.write_text(
        json.dumps(
            {"model_dir": "/weights/rel", "settings": {"served_model_name": "m"}, "loopback": True}
        )
    )

    argv = engine_cmd.argv_from_file(engine_file)

    assert argv[argv.index("--host") + 1] == "127.0.0.1"


@pytest.mark.parametrize("value", ["true", 1, None])
def test_an_engine_file_with_a_bad_loopback_gives_no_command(value: Any, tmp_path: Path) -> None:
    engine_file = tmp_path / "engine.json"
    engine_file.write_text(
        json.dumps(
            {"model_dir": "/weights/rel", "settings": {"served_model_name": "m"}, "loopback": value}
        )
    )

    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.argv_from_file(engine_file)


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


def test_toploc_layer_turns_on_hidden_state_extraction() -> None:
    import json as _json

    from trishool_miner.agent.engine import engine_cmd as ec

    argv = ec.build_argv("/w", {"served_model_name": "m", "toploc_layer": 64})
    spec = _json.loads(argv[argv.index("--speculative-config") + 1])
    kv = _json.loads(argv[argv.index("--kv-transfer-config") + 1])
    assert spec["method"] == "extract_hidden_states"
    assert spec["draft_model_config"]["hf_config"]["eagle_aux_hidden_state_layer_ids"] == [64]
    assert kv["kv_connector"] == "ExampleHiddenStatesConnector"
    assert kv["kv_connector_extra_config"]["shared_storage_path"] == ec.TOPLOC_DIR
    assert "--no-enable-chunked-prefill" in argv


def test_toploc_refuses_chunked_prefill_and_bad_layers() -> None:
    import pytest as _pytest

    from trishool_miner.agent.engine import engine_cmd as ec

    for settings in (
        {"served_model_name": "m", "toploc_layer": 64, "enable_chunked_prefill": True},
        {"served_model_name": "m", "toploc_layer": 0},
        {"served_model_name": "m", "toploc_layer": True},
    ):
        with _pytest.raises(ec.SettingsError):
            ec.build_argv("/w", settings)


def _flag(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def test_chunked_prefill_off_schedules_a_whole_max_model_len_prompt() -> None:
    """I5, 7 Dec: with chunked prefill off, a step must hold a whole prompt. A release that names
    no max_num_batched_tokens gets max_model_len; TOPLOC (which turns it off) too."""
    off = {"served_model_name": "m", "max_model_len": 4096, "enable_chunked_prefill": False}
    toploc = {"served_model_name": "m", "max_model_len": 8192, "toploc_layer": 24}

    assert _flag(engine_cmd.build_argv("/w", off), "--max-num-batched-tokens") == "4096"
    assert _flag(engine_cmd.build_argv("/w", toploc), "--max-num-batched-tokens") == "8192"
    on = {"served_model_name": "m", "max_model_len": 4096}
    assert "--max-num-batched-tokens" not in engine_cmd.build_argv("/w", on)


def test_max_num_batched_tokens_is_allowed_in_range_and_named_once() -> None:
    named = {
        "served_model_name": "m",
        "max_model_len": 4096,
        "enable_chunked_prefill": False,
        "max_num_batched_tokens": 16384,
    }
    argv = engine_cmd.build_argv("/w", named)
    assert argv.count("--max-num-batched-tokens") == 1
    assert _flag(argv, "--max-num-batched-tokens") == "16384"
    for bad in (127, 4_000_001, "4096", True):
        with pytest.raises(engine_cmd.SettingsError):
            engine_cmd.build_argv("/w", {"served_model_name": "m", "max_num_batched_tokens": bad})


def test_glm53_recipe_settings_build_the_recipe_flags() -> None:
    # vLLM recipe for zai-org/GLM-5.3 on 8x H200 (Python frontend; tokenizer mode left on auto).
    glm = {
        "served_model_name": "glm-5.3",
        "tensor_parallel_size": 8,
        "max_model_len": 262144,
        "kv_cache_dtype": "fp8",
        "tool_call_parser": "glm47",
        "enable_auto_tool_choice": True,
        "reasoning_parser": "glm47",
    }
    argv = engine_cmd.build_argv("/w", glm)
    assert _flag(argv, "--tensor-parallel-size") == "8"
    assert _flag(argv, "--max-model-len") == "262144"
    assert _flag(argv, "--kv-cache-dtype") == "fp8"
    assert _flag(argv, "--tool-call-parser") == "glm47"
    assert _flag(argv, "--reasoning-parser") == "glm47"
    assert "--enable-auto-tool-choice" in argv
    assert argv.count("--reasoning-parser") == 1


@pytest.mark.parametrize("bad", ["deepseek_r1x", "", "GLM47", None, True, 1, "glm47 --x"])
def test_reasoning_parser_outside_the_allow_list_is_refused(bad: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "reasoning_parser": bad})


# MTP, reasoning parser and the Qwen4 n-gram offload. The
# box builds each vLLM object itself from a few plain values, so a release can't widen them.


@pytest.mark.parametrize(
    "spec",
    [
        {"method": "mtp", "num_speculative_tokens": 0},
        {"method": "mtp", "num_speculative_tokens": 5},
        {"method": "mtp", "num_speculative_tokens": True},
        {"method": "mtp", "num_speculative_tokens": "2"},
        {"method": "ngram", "num_speculative_tokens": 2},
        {"method": "extract_hidden_states", "num_speculative_tokens": 1},
        {"method": "mtp"},
        {"num_speculative_tokens": 2},
        {"method": "mtp", "num_speculative_tokens": 2, "model": "/elsewhere"},
        {"method": "mtp", "num_speculative_tokens": 2, "draft_model_config": {}},
        "mtp",
        None,
    ],
)
def test_speculative_config_outside_the_allow_list_is_refused(spec: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "speculative_config": spec})


def test_mtp_and_toploc_are_refused_together() -> None:
    """Both use vLLM's one speculative slot."""
    settings = {
        "served_model_name": "m",
        "toploc_layer": 24,
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 2},
    }

    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", settings)


@pytest.mark.parametrize("tokens", [1, 4])
def test_mtp_becomes_one_compact_speculative_config_flag(tokens: int) -> None:
    settings = {
        "served_model_name": "m",
        "speculative_config": {"method": "mtp", "num_speculative_tokens": tokens},
    }

    argv = engine_cmd.build_argv("/w", settings)

    assert argv.count("--speculative-config") == 1
    assert _flag(argv, "--speculative-config") == (
        '{"method":"mtp","num_speculative_tokens":' + str(tokens) + "}"
    )


@pytest.mark.parametrize("parser", ["qwen3x", "", None, True, "deepseek_r1 --trust-remote-code"])
def test_unknown_reasoning_parser_is_refused(parser: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "reasoning_parser": parser})


@pytest.mark.parametrize("parser", engine_cmd.REASONING_PARSERS)
def test_reasoning_parser_becomes_its_flag(parser: str) -> None:
    argv = engine_cmd.build_argv("/w", {"served_model_name": "m", "reasoning_parser": parser})

    assert _flag(argv, "--reasoning-parser") == parser


@pytest.mark.parametrize("value", ["true", 1, None, {"cpu_offload": True}])
def test_ngram_cpu_offload_must_be_true_or_false(value: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "ngram_cpu_offload": value})


def test_ngram_cpu_offload_on_becomes_the_engram_config_and_off_adds_nothing() -> None:
    on = engine_cmd.build_argv("/w", {"served_model_name": "m", "ngram_cpu_offload": True})
    off = engine_cmd.build_argv("/w", {"served_model_name": "m", "ngram_cpu_offload": False})

    assert _flag(on, "--engram-config") == '{"cpu_offload":true}'
    assert "--engram-config" not in off


def _flag_check() -> Any:
    import importlib.util

    path = Path(__file__).parents[4] / "image" / "check_vllm_flags.py"
    spec = importlib.util.spec_from_file_location("check_vllm_flags", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_vllm(tmp_path: Path, source: str) -> Path:
    root = tmp_path / "vllm"
    (root / "engine").mkdir(parents=True)
    (root / "engine" / "arg_utils.py").write_text(source)
    return root


def test_the_engine_image_build_checks_exactly_the_logging_flags_the_code_passes() -> None:
    """The flags that keep request logging off must exist in the pinned vLLM: the image build
    checks each one in vLLM's own source (a help screen needs a GPU to start, the build machine
    has none), so a vLLM bump that drops one fails the build."""
    dockerfile = (Path(__file__).parents[4] / "image" / "engine.Dockerfile").read_text()
    run = dockerfile[dockerfile.index("python3 -B /tmp/check_vllm_flags.py") :].split("\n", 1)[0]
    listed = [word for word in run.split() if word.startswith("--") and "=" not in word]

    assert listed == ["--vllm-version", "--log-rules", *engine_cmd.IMAGE_CHECKED_FLAGS]
    assert set(engine_cmd.REQUEST_LOG_FLAGS) <= set(engine_cmd.IMAGE_CHECKED_FLAGS)


def test_the_engine_image_is_vllm_0_35_0_pinned_by_digest() -> None:
    """37 published vLLM advisories are fixed in 0.35.0. The default base is the v0.35.0
    multi-arch index by digest (a tag can move), and the build fails unless the installed vLLM
    says 0.35.0."""
    dockerfile = (Path(__file__).parents[4] / "image" / "engine.Dockerfile").read_text()
    default = next(line for line in dockerfile.splitlines() if line.startswith("ARG VLLM_IMAGE="))
    run = dockerfile[dockerfile.index("python3 -B /tmp/check_vllm_flags.py") :].split("\n", 1)[0]

    assert default == (
        "ARG VLLM_IMAGE=vllm/vllm-openai@sha256:"
        "626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"
    )
    assert run.split()[run.split().index("--vllm-version") + 1] == '"$VLLM_VERSION"'
    # The default build still requires 0.35.0; only a model-family build passes another version.
    assert "ARG VLLM_VERSION=0.35.0" in dockerfile.splitlines()


RULES_FILE = Path(__file__).parents[4] / "src/trishool_miner/agent/engine/engine_log_rules.py"


def vllm_at(tmp_path: Path, version: str) -> Path:
    root = tmp_path / "vllm"
    root.mkdir()
    (root / "_version.py").write_text(f"__version__ = version = '{version}'\n")
    return root


def test_the_image_build_refuses_a_vllm_with_no_audited_log_ruleset(tmp_path: Path) -> None:
    """A vLLM bump fails the build until its engine-log ruleset is audited."""
    problems = _flag_check().ruleset_problems(vllm_at(tmp_path, "0.36.0"), RULES_FILE)

    assert problems == ["vLLM 0.36.0 has no audited engine-log ruleset in engine_log_rules.py"]


def test_the_image_build_accepts_the_audited_vllm(tmp_path: Path) -> None:
    assert _flag_check().ruleset_problems(vllm_at(tmp_path, "0.35.0"), RULES_FILE) == []


def test_the_image_build_loads_a_ruleset_that_defines_dataclasses(tmp_path: Path) -> None:
    """A dataclass in the ruleset file needs its module registered while it loads: Python 3.14
    (the CPU engine's base) looks the module up for every annotation, and the build failed."""
    rules = tmp_path / "rules.py"
    rules.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class Rule:\n"
        "    pattern: str\n"
        "RULESETS = {'0.35.0': (Rule('x'),)}\n"
    )

    assert _flag_check().ruleset_problems(vllm_at(tmp_path, "0.35.0"), rules) == []


def test_the_engine_image_build_checks_the_log_ruleset_and_ships_it() -> None:
    dockerfile = (Path(__file__).parents[4] / "image" / "engine.Dockerfile").read_text()
    run = dockerfile[dockerfile.index("python3 -B /tmp/check_vllm_flags.py") :].split("\n", 1)[0]

    assert run.split()[run.split().index("--log-rules") + 1] == "/tmp/engine_log_rules.py"  # noqa: S108 - a build mount
    assert (
        "source=src/trishool_miner/agent/engine/engine_log_rules.py,"
        "target=/tmp/engine_log_rules.py" in dockerfile
    )
    assert "src/trishool_miner/agent/engine/engine_log_rules.py \\\n" in dockerfile


def test_the_dev_compose_builds_the_same_pinned_vllm() -> None:
    root = Path(__file__).parents[4] / "image"
    dockerfile = (root / "engine.Dockerfile").read_text()
    pinned = dockerfile.split("ARG VLLM_IMAGE=", 1)[1].split()[0]

    assert f"${{VLLM_IMAGE:-{pinned}}}" in (root / "compose" / "docker-compose.dev.yml").read_text()


@pytest.mark.parametrize(
    ("installed", "missing"),
    [("0.35.0", []), ("0.34.0", ["vLLM 0.34.0, want 0.35.0"]), (None, ["vLLM version unknown"])],
)
def test_the_image_check_refuses_any_other_vllm_version(
    tmp_path: Path, installed: str | None, missing: list[str]
) -> None:
    root = fake_vllm(tmp_path, "")
    if installed is not None:
        (root / "_version.py").write_text(f"__version__ = version = '{installed}'\n")

    assert _flag_check().version_problems(root, "0.35.0") == missing


def test_the_flag_check_finds_flags_and_their_no_forms(tmp_path: Path) -> None:
    root = fake_vllm(
        tmp_path,
        'parser.add_argument("--enable-log-requests", action=argparse.BooleanOptionalAction)\n'
        'parser.add_argument("--disable-log-stats", action="store_true")\n'
        "disable_uvicorn_access_log: bool = False\n",
    )

    missing = _flag_check().missing_flags(
        root, ["--no-enable-log-requests", "--disable-log-stats", "--disable-uvicorn-access-log"]
    )

    assert missing == []


@pytest.mark.parametrize(
    ("source", "flag"),
    [
        ('parser.add_argument("--disable-log-stats")\n', "--disable-uvicorn-access-log"),
        (
            'parser.add_argument("--enable-log-requests", action="store_true")\n',
            "--no-enable-log-requests",
        ),
    ],
)
def test_the_flag_check_reports_a_flag_vllm_does_not_define(
    tmp_path: Path, source: str, flag: str
) -> None:
    """A `--no-` form needs the flag defined as a BooleanOptionalAction."""
    assert _flag_check().missing_flags(fake_vllm(tmp_path, source), [flag]) == [flag]


def test_engine_keeps_its_metrics_page() -> None:
    """vLLM 0.35's `--disable-log-stats` also turns off every `vllm:*` metric (log_stats=False
    drops its default stat loggers, Prometheus included). Without them the box reports no room
    and the router never sends it a request (combined-9/10, 11 Dec). Serving stats lines carry
    counts only; request and access logging stay off."""
    assert "--disable-log-stats" not in engine_cmd.REQUEST_LOG_FLAGS
    assert "--no-enable-log-requests" in engine_cmd.REQUEST_LOG_FLAGS
    assert "--disable-uvicorn-access-log" in engine_cmd.REQUEST_LOG_FLAGS


def test_glm53_on_blackwell_may_store_its_kv_cache_in_nvfp4() -> None:
    """vLLM 0.35.0's FlashMLA sparse backend serves `nvfp4_ds_mla` on SM100 (B200/B300) for the
    DeepSeek-V3.2 attention shape GLM-5.3 shares (512 latent + 64 RoPE): half the KV bytes of fp8
    (352 B a token, not 656), so more chats fit."""
    argv = engine_cmd.build_argv("/w", {"served_model_name": "m", "kv_cache_dtype": "nvfp4_ds_mla"})

    assert _flag(argv, "--kv-cache-dtype") == "nvfp4_ds_mla"


@pytest.mark.parametrize(
    "bad", ["nvfp4", "nvfp4_4over6", "mxfp4_mla", "NVFP4_DS_MLA", "turboquant_4bit_nc"]
)
def test_kv_cache_dtypes_outside_the_allow_list_are_refused(bad: str) -> None:
    """Plain `nvfp4` is not a sparse-MLA cache in vLLM 0.35.0, so GLM-5.3 could not start on it."""
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "kv_cache_dtype": bad})


# The Rust front end (an image profile's `rust_frontend`): the build checks the binary is in the
# installed vLLM, its log calls are audited, and vLLM hands it the start-up limit.

GLM54_VLLM = "0.1.dev26450+g3f71d086c"


def rust_vllm_at(tmp_path: Path, version: str = GLM54_VLLM) -> Path:
    root = vllm_at(tmp_path, version)
    (root / "vllm-rs").write_bytes(b"\x7fELF")
    (root / "vllm-rs").chmod(0o755)
    (root / "v1").mkdir()
    (root / "v1" / "utils.py").write_text(
        'args_dict["engine_ready_timeout_secs"] = envs.VLLM_ENGINE_READY_TIMEOUT_S\n'
    )
    return root


def test_the_image_build_accepts_an_audited_rust_front_end(tmp_path: Path) -> None:
    assert _flag_check().rust_frontend_problems(rust_vllm_at(tmp_path), RULES_FILE) == []


def test_the_image_build_refuses_a_vllm_with_no_rust_binary(tmp_path: Path) -> None:
    root = rust_vllm_at(tmp_path)
    (root / "vllm-rs").unlink()

    assert _flag_check().rust_frontend_problems(root, RULES_FILE) == [
        "the installed vLLM has no executable vllm-rs"
    ]


def test_the_image_build_refuses_an_unaudited_rust_front_end(tmp_path: Path) -> None:
    root = rust_vllm_at(tmp_path, "0.35.0")

    assert _flag_check().rust_frontend_problems(root, RULES_FILE) == [
        "vLLM 0.35.0 has no audited Rust front-end log ruleset in engine_log_rules.py"
    ]


def test_the_image_build_refuses_a_rust_launch_without_the_ready_limit(tmp_path: Path) -> None:
    """vllm-rs gives up after 600 s unless vLLM passes it VLLM_ENGINE_READY_TIMEOUT_S; GLM-5.4
    needs ~35 min to start (24 Dec: three runs failed exactly so)."""
    root = rust_vllm_at(tmp_path)
    (root / "v1" / "utils.py").write_text("args_dict = {}\n")

    assert _flag_check().rust_frontend_problems(root, RULES_FILE) == [
        "vLLM does not pass VLLM_ENGINE_READY_TIMEOUT_S to vllm-rs"
    ]


def test_the_engine_image_build_checks_the_rust_front_end_when_its_profile_asks() -> None:
    dockerfile = (Path(__file__).parents[4] / "image" / "engine.Dockerfile").read_text()

    assert "--rust-frontend" in dockerfile
    assert "rust_frontend" in dockerfile


# ---- RAM overflow (window 27 Dec): vLLM's OffloadingConnector, off unless a release sizes it ----
OFFLOAD = {"served_model_name": "m", "kv_offload_gib": 64}


def _kv_transfer(argv: list[str]) -> dict[str, Any]:
    assert argv.count("--kv-transfer-config") == 1
    return json.loads(argv[argv.index("--kv-transfer-config") + 1])


def test_kv_offload_turns_on_the_offloading_connector_sized_in_gib() -> None:
    argv = engine_cmd.build_argv("/w", OFFLOAD)
    assert _kv_transfer(argv) == {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": 64 * 2**30},
    }


def test_kv_offload_is_off_when_unset() -> None:
    argv = engine_cmd.build_argv("/w", {"served_model_name": "m"})
    assert "--kv-transfer-config" not in argv
    assert "OffloadingConnector" not in " ".join(argv)


@pytest.mark.parametrize("value", [0, -1, 4097, True, "64", 1.5, None])
def test_kv_offload_out_of_range_is_refused(value: Any) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", {"served_model_name": "m", "kv_offload_gib": value})


def test_kv_offload_and_toploc_cannot_share_the_one_kv_transfer_slot() -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv("/w", OFFLOAD | {"toploc_layer": 64})


def test_kv_offload_never_uses_the_simple_cpu_connector() -> None:
    argv = " ".join(engine_cmd.build_argv("/w", OFFLOAD))
    assert "SimpleCPUOffloadConnector" not in argv


def test_the_image_build_checks_the_kv_transfer_flag() -> None:
    assert "--kv-transfer-config" in engine_cmd.IMAGE_CHECKED_FLAGS


def _processor(tmp_path: Path, body: dict[str, Any]) -> Path:
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(body), encoding="utf-8")
    return tmp_path


GLM_PROCESSOR = {
    "image_processor_type": "Glm4vImageProcessor",
    "size": {"shortest_edge": 12544, "longest_edge": 47040000},
    "patch_size": 14,
    "temporal_patch_size": 2,
    "merge_size": 2,
}


def test_max_pixels_floor_comes_from_a_glm_model(tmp_path: Path) -> None:
    """OP-66: GLM's processor counts both temporal frames of an image, so a cap below
    shortest_edge x temporal_patch_size (25,088) contradicts its own minimum."""
    model = _processor(tmp_path, GLM_PROCESSOR)
    for pixels in (784, 1568, 25_087):
        with pytest.raises(engine_cmd.SettingsError):
            engine_cmd.build_argv(model, {"served_model_name": "m", "max_pixels": pixels})
    argv = engine_cmd.build_argv(model, {"served_model_name": "m", "max_pixels": 25_088})
    assert argv[argv.index("--mm-processor-kwargs") + 1] == '{"max_pixels":25088}'


def test_max_pixels_floor_from_a_min_pixels_model(tmp_path: Path) -> None:
    """A Qwen-style processor names min_pixels and checks the area alone (no temporal factor)."""
    model = _processor(
        tmp_path,
        {
            "image_processor_type": "Qwen2VLImageProcessor",
            "min_pixels": 3136,
            "temporal_patch_size": 2,
        },
    )
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.build_argv(model, {"served_model_name": "m", "max_pixels": 3135})
    assert "--mm-processor-kwargs" in engine_cmd.build_argv(
        model, {"served_model_name": "m", "max_pixels": 3136}
    )


@pytest.mark.parametrize(
    "body",
    [
        None,
        "not json",
        [],
        {"size": {"shortest_edge": "x"}},
        {"min_pixels": -5},
        {"min_pixels": True},
    ],
)
def test_max_pixels_floor_without_a_usable_processor_stays_784(tmp_path: Path, body: Any) -> None:
    if body is not None:
        text = body if isinstance(body, str) else json.dumps(body)
        (tmp_path / "preprocessor_config.json").write_text(text, encoding="utf-8")
    assert engine_cmd.max_pixels_floor(tmp_path) == 784
    argv = engine_cmd.build_argv(tmp_path, {"served_model_name": "m", "max_pixels": 784})
    assert argv[argv.index("--mm-processor-kwargs") + 1] == '{"max_pixels":784}'


def test_max_pixels_floor_never_reads_outside_the_model(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(GLM_PROCESSOR), encoding="utf-8")
    model = tmp_path / "model"
    model.mkdir()
    (model / "preprocessor_config.json").symlink_to(outside)
    assert engine_cmd.max_pixels_floor(model) == 784
