"""The engine image's CPU patch for vLLM 0.35's hidden-states connector (TOPLOC extraction)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

PATCH = Path(__file__).resolve().parents[4] / "image" / "patch_hidden_states_cpu.py"

# The part of vLLM 0.35.0's example_hidden_states_connector.py the patch rewrites, as shipped.
GPU_BLOCK = """        copy_stream = self._get_copy_stream()

        # Ensure the copy stream sees all prior writes on the default stream.
        ready_event = torch.cuda.Event()
        ready_event.record()
        copy_stream.wait_event(ready_event)

        with torch.cuda.stream(copy_stream):
            with gpu_sync_allowed():
                slot_mapping_gpu = slot_mapping.to(
                    device=self._kv_cache.device, non_blocking=True
                )
            hidden_states_gpu = extract_from_kv_cache(
                self._kv_cache, slot_mapping_gpu, num_tokens
            )
            # Async DtoH copy into pinned host memory.
            pinned_hs = torch.empty_like(
                hidden_states_gpu, device="cpu", pin_memory=True
            )
            pinned_hs.copy_(hidden_states_gpu, non_blocking=True)

        # Record completion of this copy on the copy stream.
        copy_done = torch.cuda.Event()
        copy_done.record(copy_stream)
"""
SOURCE = (
    "class Connector:\n    def _submit_async_write(self, pending):\n"
    "        num_tokens = 3\n" + GPU_BLOCK + "        tensors = {'hidden_states': pinned_hs}\n"
    "        self.events[pending] = copy_done\n"
)


def load():
    spec = importlib.util.spec_from_file_location("patch_hidden_states_cpu", PATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cpu_branch_added_and_gpu_path_kept_line_for_line():
    new = load().patch_text(SOURCE)
    compile(new, "connector.py", "exec")
    assert 'if self._kv_cache.device.type == "cpu":' in new
    assert "copy_done = _TrishoolCopyDone()" in new
    # Every GPU line survives, only indented one level under `else:`.
    for line in GPU_BLOCK.splitlines():
        if line.strip():
            assert ("    " + line) in new
    done = {}
    exec(compile(new, "connector.py", "exec"), done)  # noqa: S102 - our own patched test text
    marker = done["_TrishoolCopyDone"]()
    assert marker.query() is True
    assert marker.synchronize() is None


def test_refuses_changed_source_and_a_second_run():
    patch = load()
    with pytest.raises(SystemExit, match="source changed"):
        patch.patch_text(SOURCE.replace("pin_memory=True", "pin_memory=is_pin_memory_available()"))
    with pytest.raises(SystemExit, match="source changed"):
        patch.patch_text(SOURCE.replace("        copy_done.record(copy_stream)\n", ""))
    with pytest.raises(SystemExit, match="already patched"):
        patch.patch_text(patch.patch_text(SOURCE))
