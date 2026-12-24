"""In-container patch: let vLLM's GLM-5.4 (glm_loop) model load ModelOpt mixed (NVFP4) checkpoints.

Bug: GlmLoopModel builds 106 *virtual* layer slots (26 prelude + 28x2 loop + 24 coda) and asks
quant_config.get_quant_method(prefix) with the virtual slot number. ModelOptMixedPrecisionConfig
looks that prefix up in `quantized_layers`, whose keys use *physical* layer ids (3..77). Coda slots
82..105 (physical 54..77) find no entry -> experts built unquantized (BF16, no input_scale params)
-> the checkpoint's physical-54 `input_scale` (renamed to slot 82) hits
KeyError '...layers.82.mlp.experts.routed_experts.w2_input_scale'.

Fix: right after the layout is resolved, rewrite quantized_layers keys from physical ids to every
virtual slot that runs that physical layer. Idempotent. Run once before `vllm serve`:
    python3 image/patch_glm_loop_nvfp4.py (engine.Dockerfile GLM_LOOP_PATCH=1)
"""

import importlib.util
import pathlib
import sys

spec = importlib.util.find_spec("vllm.models.glm_loop.nvidia.model")
if spec is None or spec.origin is None:
    sys.exit("vllm.models.glm_loop.nvidia.model not found")
path = pathlib.Path(spec.origin)
src = path.read_text()
MARK = "# [patch] glm_loop quantized_layers -> virtual slots"
if MARK in src:
    print("already patched:", path)
    sys.exit(0)

anchor = "        layout = resolve_glm_loop_layout(config)\n        self.config = config\n"
if src.count(anchor) != 1:
    sys.exit(f"anchor found {src.count(anchor)} times in {path}; not patching")

inject = (
    anchor
    + f"""        {MARK}
        _qc = vllm_config.quant_config
        _ql = getattr(_qc, "quantized_layers", None)
        if isinstance(_ql, dict) and not getattr(_qc, "_glm_loop_slot_keys", False):
            _slots = {{}}
            for _slot, _phys in enumerate(layout.effective_to_physical):
                _slots.setdefault(_phys, []).append(_slot)
            _key_re = re.compile(r"^(.*?layers\\.)(\\d+)(\\..*)$")
            _new = {{}}
            for _key, _info in _ql.items():
                _m = _key_re.match(_key)
                if _m is None:
                    _new[_key] = _info
                    continue
                for _slot in _slots.get(int(_m.group(2)), ()):
                    _new[f"{{_m.group(1)}}{{_slot}}{{_m.group(3)}}"] = _info
            _qc.quantized_layers = _new
            _qc._glm_loop_slot_keys = True
"""
)
path.write_text(src.replace(anchor, inject))
# drop stale bytecode so the edit is picked up
for pyc in path.parent.glob("__pycache__/model.*.pyc"):
    pyc.unlink()
print("patched:", path)
