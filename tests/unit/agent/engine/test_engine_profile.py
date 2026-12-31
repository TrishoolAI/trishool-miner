"""The engine image profile (GLM-5.4 at TP4, 24 Dec): fixed flags pinned by the image digest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.engine import engine_cmd

ROOT = Path(__file__).resolve().parents[4]
GLM54 = json.loads((ROOT / "image/profiles/glm54-tp4.json").read_text())
# The rollback image (E2, 27 Dec window): today's prod engine, Python front end, text only.
GLM54_TEXT = json.loads((ROOT / "image/profiles/glm54-tp4-text.json").read_text())
SETTINGS = {
    "served_model_name": "glm-5.3-alpha",
    "tensor_parallel_size": 4,
    "max_model_len": 131072,
    "kv_cache_dtype": "nvfp4_ds_mla",
    "tool_call_parser": "glm47",
    "reasoning_parser": "glm47",
    "enable_auto_tool_choice": True,
    "ready_timeout_s": 3600,
}
VLLM_SETTINGS = {k: v for k, v in SETTINGS.items() if k != "ready_timeout_s"}


def _weights(tmp_path: Path, draft: bool = True) -> Path:
    model = tmp_path / "hf-root"
    model.mkdir()
    if draft:
        (model / "draft").mkdir()
        (model / "draft" / "config.json").write_text("{}")
    return model


def _flag(argv: list[str], flag: str) -> str:
    assert argv.count(flag) == 1, flag
    return argv[argv.index(flag) + 1]


def test_glm54_profile_gives_the_measured_command(tmp_path: Path) -> None:
    model = _weights(tmp_path)
    profile = engine_cmd.parse_profile(GLM54)
    argv = engine_cmd.build_argv(model, VLLM_SETTINGS, profile=profile)
    assert _flag(argv, "--attention-backend") == "FLASHINFER_MLA_SPARSE"
    assert json.loads(_flag(argv, "--kernel-config")) == {
        "sparse_indexer_topk_backend": "flashinfer_gvr2"
    }
    assert json.loads(_flag(argv, "--limit-mm-per-prompt")) == {"video": 0, "audio": 0}
    assert json.loads(_flag(argv, "--speculative-config")) == {
        "method": "dflash",
        "model": str((model / "draft").resolve()),
        "num_speculative_tokens": 5,
        "attention_backend": "FLASH_ATTN",
        "kv_cache_dtype": "auto",
        # vLLM's GLM-5.4 recipe: drafted tokens sampled, checked a block at a time (27 Dec window)
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
    }
    assert _flag(argv, "--kv-cache-dtype") == "nvfp4_ds_mla"
    assert _flag(argv, "--tensor-parallel-size") == "4"
    # privacy flags still last and unchanged
    assert "--no-enable-log-requests" in argv
    assert "--disable-uvicorn-access-log" in argv


def test_a_release_naming_mtp_falls_back_with_no_new_image(tmp_path: Path) -> None:
    model = _weights(tmp_path)
    settings = VLLM_SETTINGS | {
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 3}
    }
    argv = engine_cmd.build_argv(model, settings, profile=engine_cmd.parse_profile(GLM54))
    assert json.loads(_flag(argv, "--speculative-config")) == {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }


def test_no_draft_folder_means_no_draft(tmp_path: Path) -> None:
    model = _weights(tmp_path, draft=False)
    argv = engine_cmd.build_argv(model, VLLM_SETTINGS, profile=engine_cmd.parse_profile(GLM54))
    assert "--speculative-config" not in argv


def test_a_draft_symlink_out_of_the_weights_is_ignored(tmp_path: Path) -> None:
    model = _weights(tmp_path, draft=False)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "config.json").write_text("{}")
    (model / "draft").symlink_to(outside)
    argv = engine_cmd.build_argv(model, VLLM_SETTINGS, profile=engine_cmd.parse_profile(GLM54))
    assert "--speculative-config" not in argv


def test_without_a_profile_the_command_is_unchanged(tmp_path: Path) -> None:
    model = _weights(tmp_path)
    assert engine_cmd.build_argv(model, VLLM_SETTINGS) == engine_cmd.build_argv(
        model, VLLM_SETTINGS, profile=None
    )
    argv = engine_cmd.build_argv(model, VLLM_SETTINGS)
    assert "--attention-backend" not in argv and "--speculative-config" not in argv


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"attention_backend": "TRITON_MLA"},
        {"kernel_config": {"sparse_indexer_topk_backend": "other"}},
        {"text_only": "yes"},
        {"rust_frontend": "yes"},
        {"rust_frontend": 1},
        {"ready_timeout_s": 60},
        {"ready_timeout_s": 99999},
        {"draft": GLM54["draft"] | {"dir": "../x"}},
        {"draft": GLM54["draft"] | {"dir": "/abs"}},
        {"draft": GLM54["draft"] | {"method": "eagle"}},
        {"draft": GLM54["draft"] | {"attention_backend": "FLASHINFER_MLA_SPARSE"}},
        {"draft": GLM54["draft"] | {"kv_cache_dtype": "nvfp4_ds_mla"}},
        {"draft": GLM54["draft"] | {"num_speculative_tokens": 99}},
        {"draft": GLM54["draft"] | {"trust_remote_code": True}},
        {"draft": GLM54["draft"] | {"draft_sample_method": "random"}},
        {"draft": GLM54["draft"] | {"draft_sample_method": True}},
        {"draft": GLM54["draft"] | {"rejection_sample_method": "synthetic"}},
        {"draft": GLM54["draft"] | {"rejection_sample_method": "fly"}},
    ],
)
def test_profile_values_off_the_allow_list_are_refused(change: dict[str, Any]) -> None:
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.parse_profile(GLM54 | change)


def test_profile_env_sets_only_the_start_up_limits_and_the_front_end() -> None:
    env = engine_cmd.profile_env(engine_cmd.parse_profile(GLM54))
    assert env == {
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        "VLLM_RPC_TIMEOUT": "600000",
        "VLLM_USE_RUST_FRONTEND": "1",
    }
    assert engine_cmd.profile_env(None) == {}


def test_a_profile_without_the_rust_switch_keeps_the_python_front_end() -> None:
    profile = engine_cmd.parse_profile(GLM54 | {"rust_frontend": False})
    assert "VLLM_USE_RUST_FRONTEND" not in engine_cmd.profile_env(profile)
    without = {k: v for k, v in GLM54.items() if k != "rust_frontend"}
    assert "VLLM_USE_RUST_FRONTEND" not in engine_cmd.profile_env(engine_cmd.parse_profile(without))


def test_glm54_takes_images_through_the_rust_front_end(tmp_path: Path) -> None:
    """GLM-5.4's vLLM build preprocesses images only in its Rust front end (26 Dec). The image
    count is the release's; video and audio stay off."""
    profile = engine_cmd.parse_profile(GLM54)
    assert profile["rust_frontend"] is True and profile["text_only"] is False
    argv = engine_cmd.build_argv(
        _weights(tmp_path), VLLM_SETTINGS | {"limit_mm_per_prompt": 8}, profile=profile
    )
    assert json.loads(_flag(argv, "--limit-mm-per-prompt")) == {"image": 8, "video": 0, "audio": 0}


def test_the_rust_front_end_gets_no_media_domain_flag(tmp_path: Path) -> None:
    """vllm-rs refuses --allowed-media-domains at start; it fetches no URL the box lets through
    (only inline data: images pass the box's allow-list). The privacy flags stay."""
    argv = engine_cmd.build_argv(
        _weights(tmp_path), VLLM_SETTINGS, profile=engine_cmd.parse_profile(GLM54)
    )
    assert "--allowed-media-domains" not in argv
    assert "media.invalid" not in argv
    assert argv[-2:] == list(engine_cmd.REQUEST_LOG_FLAGS)


def test_the_python_front_end_keeps_the_media_domain_flag(tmp_path: Path) -> None:
    profile = engine_cmd.parse_profile(GLM54 | {"rust_frontend": False, "text_only": True})
    argv = engine_cmd.build_argv(_weights(tmp_path), VLLM_SETTINGS, profile=profile)
    assert _flag(argv, "--allowed-media-domains") == "media.invalid"
    assert json.loads(_flag(argv, "--limit-mm-per-prompt")) == {"image": 0, "video": 0, "audio": 0}


def test_load_profile_reads_the_file_next_to_it(tmp_path: Path) -> None:
    path = tmp_path / "engine_profile.json"
    assert engine_cmd.load_profile(path) is None
    path.write_text(json.dumps(GLM54))
    assert engine_cmd.load_profile(path) == engine_cmd.parse_profile(GLM54)
    path.write_text("{bad")
    with pytest.raises(engine_cmd.SettingsError):
        engine_cmd.load_profile(path)


def test_the_agent_package_carries_no_profile() -> None:
    assert not engine_cmd.PROFILE_FILE.exists()


def test_argv_from_file_uses_the_image_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _weights(tmp_path)
    profile_file = tmp_path / "engine_profile.json"
    profile_file.write_text(json.dumps(GLM54))
    monkeypatch.setattr(engine_cmd, "PROFILE_FILE", profile_file)
    monkeypatch.setattr(engine_cmd.load_profile, "__defaults__", (profile_file,))
    engine_file = tmp_path / "engine.json"
    engine_file.write_text(json.dumps({"model_dir": str(model), "settings": VLLM_SETTINGS}))
    argv = engine_cmd.argv_from_file(engine_file)
    assert _flag(argv, "--attention-backend") == "FLASHINFER_MLA_SPARSE"


def test_draft_sampling_keys_are_optional(tmp_path: Path) -> None:
    """A draft without them keeps vLLM's defaults (greedy drafts, standard check): the rollback."""
    plain = {k: v for k, v in GLM54["draft"].items() if not k.endswith("_sample_method")}
    profile = engine_cmd.parse_profile(GLM54 | {"draft": plain})
    spec = json.loads(
        _flag(
            engine_cmd.build_argv(_weights(tmp_path), VLLM_SETTINGS, profile=profile),
            "--speculative-config",
        )
    )
    assert "draft_sample_method" not in spec and "rejection_sample_method" not in spec


def test_the_rollback_profile_is_todays_text_only_python_engine(tmp_path: Path) -> None:
    profile = engine_cmd.parse_profile(GLM54_TEXT)
    assert profile["text_only"] is True and profile["rust_frontend"] is False
    assert {
        k: v
        for k, v in GLM54_TEXT.items()
        if k not in ("name", "text_only", "rust_frontend", "draft")
    } == {
        k: v for k, v in GLM54.items() if k not in ("name", "text_only", "rust_frontend", "draft")
    }
    argv = engine_cmd.build_argv(
        _weights(tmp_path), VLLM_SETTINGS | {"limit_mm_per_prompt": 4}, profile=profile
    )
    assert json.loads(_flag(argv, "--limit-mm-per-prompt")) == {"image": 0, "video": 0, "audio": 0}
    assert "--allowed-media-domains" in argv
    assert "VLLM_USE_RUST_FRONTEND" not in engine_cmd.profile_env(profile)
    spec = json.loads(_flag(argv, "--speculative-config"))
    assert "draft_sample_method" not in spec and "rejection_sample_method" not in spec


def test_the_window_engine_takes_the_ram_overflow_beside_its_draft(tmp_path: Path) -> None:
    argv = engine_cmd.build_argv(
        _weights(tmp_path),
        VLLM_SETTINGS | {"kv_offload_gib": 200},
        profile=engine_cmd.parse_profile(GLM54),
    )
    assert "--speculative-config" in argv
    assert json.loads(_flag(argv, "--kv-transfer-config"))["kv_connector"] == "OffloadingConnector"
