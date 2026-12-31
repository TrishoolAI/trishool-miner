"""Install the GLM-5.4 DFlash observer only into an opted-in engine image.

Use --check /path/to/vllm to validate the source and compile both changed
modules in memory. Never edit the model forward, layers, graph or draft path.
"""

import argparse
import ast
import importlib.util
import shutil
from pathlib import Path
from textwrap import indent


def one(items, description):
    found = list(items)
    if len(found) != 1:
        raise ValueError(f"expected one {description}, found {len(found)}")
    return found[0]


def named(node, name):
    return one((n for n in node.body if getattr(n, "name", None) == name), name)


def scheduler(source):
    method = named(named(ast.parse(source), "NewRequestData"), "from_request")
    ret = one((n for n in method.body if isinstance(n, ast.Return)), "NewRequestData return")
    if not isinstance(ret.value, ast.Call) or ast.unparse(ret.value.func) != "cls":
        raise ValueError("unexpected NewRequestData constructor")
    lines = source.splitlines(keepends=True)
    lines[ret.lineno - 1] = lines[ret.lineno - 1].replace("return cls(", "created = cls(", 1)
    if "created = cls(" not in lines[ret.lineno - 1]:
        raise ValueError("expected direct constructor")
    # NewRequestData is pickled. Only marked requests gain an extra instance field.
    lines.insert(
        ret.end_lineno,
        indent(
            'if request.cache_salt and request.cache_salt.startswith("df5:"):\n'
            "    created._df5_ticket = request.cache_salt[4:]\n"
            "return created\n",
            " " * ret.col_offset,
        ),
    )
    return "".join(lines)


def worker(source, network="loopback", shape=None):
    if network not in ("loopback", "box"):
        raise ValueError("unsupported engine network")
    host = "127.0.0.1" if network == "loopback" else "0.0.0.0"  # noqa: S104
    if "_df5" in source:
        raise ValueError("worker already instrumented")
    # No shape: the module's own defaults (GLM-5.4).
    extra = "" if shape is None else "".join(f", {k}={v!r}" for k, v in shape.items())
    runner = named(ast.parse(source), "GPUModelRunner")
    edits = []

    def add(method, statement, code, *, before=False):
        node = one(
            (
                n
                for n in ast.walk(named(runner, method))
                if isinstance(n, (ast.Assign, ast.Expr)) and ast.unparse(n) == statement
            ),
            statement,
        )
        index = node.lineno - 1 if before else node.end_lineno
        edits.append((index, indent(code + "\n", " " * node.col_offset)))

    add("__init__", "self.use_aux_hidden_state_outputs = False", "self._df5 = None")
    add(
        "load_model",
        "set_eagle3_aux_hidden_state_layers(self.model, self.speculative_config, self.use_pp)",
        "from vllm._trishool_dflash import create_recorder\n"
        f"self._df5 = create_recorder(self, {host!r}{extra})",
    )
    add(
        "_remove_request",
        "self.model_state.remove_request(req_id)",
        "if self._df5 is not None and self._df5.pending:\n    self._df5.forget(req_id)",
    )
    add(
        "add_requests",
        "prompt_len = new_req_data.prompt_len",
        'if self._df5 is not None and (ticket := getattr(new_req_data, "_df5_ticket", None)):\n'
        "    self._df5.arm(req_id, ticket, prompt_len)",
    )
    # sample_tokens runs outside captured graphs. PP, PCP, adaptive verification
    # and fast KV sharing must be disabled for this packed-row mapping.
    add(
        "sample_tokens",
        "draft_hidden_states = hidden_states",
        "if (self._df5 is not None and self._df5.pending and input_batch.has_prefill\n"
        "        and self.adaptive_verification is None):\n"
        "    self._df5.snapshot(input_batch, aux_hidden_states)",
        before=True,
    )
    lines = source.splitlines(keepends=True)
    for index, text in sorted(edits, reverse=True):
        lines.insert(index, text)
    return "".join(lines)


def shape_of(text):
    """`LAYERS:WIDTH:TP`, e.g. `2,10,18,26,34:4096:1`; empty means GLM-5.4's."""
    if not text:
        return None
    layers, width, tp = text.split(":")
    shape = {"layers": tuple(map(int, layers.split(","))), "width": int(width), "tp": int(tp)}
    if min(shape["layers"]) < 0 or shape["width"] < 1 or shape["tp"] < 1:
        raise ValueError("bad capture shape")
    return shape


def patch(root, module=None, network="loopback", shape=None):
    if "0.1.dev26450+g3f71d086c" not in (root / "_version.py").read_text():
        raise ValueError("unexpected GLM vLLM version")
    gpu = root / "v1/worker/gpu"
    batch = named(ast.parse((gpu / "input_batch.py").read_text()), "InputBatch")
    fields = {ast.unparse(n.target) for n in batch.body if isinstance(n, ast.AnnAssign)}
    required = {
        "num_tokens",
        "req_ids",
        "is_prefilling_np",
        "prefill_len_np",
        "has_prefill",
        "query_start_loc_np",
        "num_scheduled_tokens",
        "num_computed_prefill_tokens_np",
    }
    if required - fields:
        raise ValueError(f"missing packed batch metadata: {sorted(required - fields)}")
    if "self.cache_salt" not in (root / "v1/request.py").read_text():
        raise ValueError("missing request cache salt")
    if (
        "from vllm.v1.worker.gpu.model_runner import GPUModelRunner"
        not in (root / "v1/worker/gpu_worker.py").read_text()
    ):
        raise ValueError("unsupported model runner")
    sched_file = root / "v1/core/sched/output.py"
    runner_file = gpu / "model_runner.py"
    changed = {
        sched_file: scheduler(sched_file.read_text()),
        runner_file: worker(runner_file.read_text(), network, shape),
    }
    for path, source in changed.items():
        compile(source, str(path), "exec")
    if module is not None:
        compile(module.read_text(), str(module), "exec")
        shutil.copyfile(module, root / "_trishool_dflash.py")
        for path, source in changed.items():
            path.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", type=Path, metavar="PACKAGE_DIR")
    group.add_argument("--install", type=Path, metavar="MODULE")
    parser.add_argument("--network", choices=("loopback", "box"), default="loopback")
    parser.add_argument("--shape", type=shape_of, default="", metavar="LAYERS:WIDTH:TP")
    args = parser.parse_args()
    if args.check:
        patch(args.check, network=args.network, shape=args.shape)
        print("checked DFlash integration points (no files written)")
    else:
        spec = importlib.util.find_spec("vllm")
        if not spec or not spec.origin:
            raise SystemExit("vllm not installed")
        patch(Path(spec.origin).parent, args.install, args.network, args.shape)
        print("installed DFlash observation for research")
