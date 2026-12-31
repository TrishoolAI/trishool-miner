"""Image-only, read-only export of the target model's existing DFlash auxiliary outputs.

The runner owns Recorder and produces into Pool. Only the private HTTP thread
reads completed buffers. There is no disk persistence or request-body logging. Nothing here may
raise into the runner: a fault turns capture off until restart and answers go on.
"""

from __future__ import annotations

import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from queue import Empty, SimpleQueue
from time import monotonic

# GLM-5.4's draft. An engine image for another model names its own (image/dflash.Dockerfile).
LAYERS = (82, 88, 94, 100, 106)
WIDTH = 6144
TP = 4
COUNT = len(LAYERS)
CAPACITY = 4
TTL = 1800
TICKET = re.compile(r"[0-9a-f]{32}")


class Recorder:
    def __init__(self, submit):
        self.pending: dict[str, tuple[str, int]] = {}
        self.submit = submit
        self.is_off = False

    def _guarded(self, step, *args):
        """Runs one step. The runner shares its batch with ordinary requests, so a fault here
        drops every pending capture and turns capture off, and never reaches the runner."""
        if self.is_off:
            return
        try:
            step(*args)
        except Exception as error:  # noqa: BLE001
            self.is_off = True
            self.pending.clear()
            # The kind only: a message could name a request.
            print(f"dflash capture off: {type(error).__name__}", file=sys.stderr, flush=True)

    def arm(self, req_id, ticket, prompt):
        self._guarded(self._arm, req_id, ticket, prompt)

    def snapshot(self, batch, layers):
        self._guarded(self._snapshot, batch, layers)

    def _arm(self, req_id, ticket, prompt):
        if len(self.pending) < CAPACITY and prompt > 0 and TICKET.fullmatch(ticket):
            self.pending[req_id] = ticket, prompt

    def forget(self, req_id):
        self.pending.pop(req_id, None)

    def _snapshot(self, batch, layers):
        # These are CPU scheduling arrays in packed input order. Do not index
        # logits or include speculative, padded or resumed tokens.
        for i, req_id in enumerate(batch.req_ids):
            job = self.pending.get(req_id)
            if job is None or not batch.is_prefilling_np[i]:
                continue
            ticket, prompt = job
            computed = int(batch.num_computed_prefill_tokens_np[i])
            count = int(batch.num_scheduled_tokens[i])
            if computed + count < prompt:
                continue
            self.forget(req_id)
            start, end = map(int, batch.query_start_loc_np[i : i + 2])
            if (
                computed >= 0
                and count > 0
                and batch.prefill_len_np[i] == prompt == computed + count
                and 0 <= start < end <= batch.num_tokens
                and end - start == count
            ):
                self.submit(ticket, prompt, layers, end - 1)


def valid_rows(layers, row, dtype, count=COUNT, width=WIDTH):
    return (
        isinstance(layers, (tuple, list))
        and len(layers) == count
        and row >= 0
        and all(
            t is not None
            and t.is_cuda
            and t.dtype == dtype
            and t.ndim == 2
            and t.shape[1] == width
            and t.shape[0] > row
            for t in layers
        )
    )


class _Slot:
    def __init__(self, torch, count=COUNT, width=WIDTH):
        self.torch = torch
        self.host = torch.empty((count, width), device="cpu", dtype=torch.bfloat16, pin_memory=True)
        self.event = torch.cuda.Event()

    def copy(self, layers, row):
        # Copy on the producer stream, before vLLM can reuse the graph outputs.
        for i, tensor in enumerate(layers):
            self.host[i].copy_(tensor[row], non_blocking=True)
        self.event.record()

    def complete(self):
        return self.event.query()

    def take_bytes(self):
        return self.host.view(self.torch.uint8).numpy().tobytes()

    def clear(self):
        with self.torch.inference_mode():
            self.host.zero_()


class Pool:
    """Fixed inventory. The runner never waits on a reader, event or free slot."""

    def __init__(self, slots):
        self.free = SimpleQueue()
        self.ready = SimpleQueue()
        self.waiting = {}
        self.retired = []
        self.replaced = []
        for slot in slots:
            self.free.put(slot)

    def put(self, ticket, prompt, layers, row):
        try:
            slot = self.free.get_nowait()
        except Empty:
            return
        try:
            slot.copy(layers, row)
        except Exception:
            # A partial async transfer may still own the buffer. Never recycle it.
            self.retired.append(slot)
            raise
        self.ready.put((ticket, monotonic() + TTL, prompt, slot))

    def reap(self, now):
        while True:
            try:
                ticket, expires, prompt, slot = self.ready.get_nowait()
            except Empty:
                break
            # A request preempted while its first token is in flight runs its prompt again and is
            # captured twice: keep the newer sample and give the older buffer back.
            older = self.waiting.pop(ticket, None)
            if older is not None:
                self.replaced.append(older[2])
            self.waiting[ticket] = (expires, prompt, slot)
        for slot in [slot for slot in self.replaced if slot.complete()]:
            self.replaced.remove(slot)
            slot.clear()
            self.free.put(slot)
        for ticket, (expires, _, slot) in list(self.waiting.items()):
            if now >= expires and slot.complete():
                del self.waiting[ticket]
                slot.clear()
                self.free.put(slot)

    def take(self, ticket):
        now = monotonic()
        self.reap(now)
        item = self.waiting.get(ticket)
        if item is None:
            return None
        expires, prompt, slot = item
        if now >= expires or not slot.complete():
            return None
        del self.waiting[ticket]
        try:
            return prompt, slot.take_bytes()
        finally:
            slot.clear()
            self.free.put(slot)


def server(pool, address):
    class Reader(BaseHTTPRequestHandler):
        timeout = 1.0

        def log_message(self, *args):
            pass

        def do_POST(self):
            result = None
            if self.path == "/take" and self.headers.get("Content-Length") == "32":
                ticket = self.rfile.read(32).decode("ascii", errors="replace")
                if TICKET.fullmatch(ticket):
                    result = pool.take(ticket)
            if result is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            prompt, data = result
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Prompt-Tokens", str(prompt))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    class PrivateServer(HTTPServer):
        def service_actions(self):
            pool.reap(monotonic())

        def handle_error(self, request, client_address):
            pass  # Never log the request or its one-time ticket.

    return PrivateServer(address, Reader)


def create_recorder(runner, host="127.0.0.1", layers=LAYERS, width=WIDTH, tp=TP):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.models.interfaces import get_eagle_decoder

    decoder = get_eagle_decoder(runner.model)
    if (
        sys.byteorder != "little"
        or runner.speculative_config.method != "dflash"
        or runner.speculative_config.enable_adaptive_verification
        or runner.parallel_config.tensor_parallel_size != tp
        or runner.parallel_config.data_parallel_size != 1
        or runner.use_pp
        or runner.pcp_manager is not None
        or runner.cache_config.kv_sharing_fast_prefill
        or decoder is None
        or tuple(decoder.aux_hidden_state_layers) != tuple(layers)
    ):
        raise RuntimeError("unsupported DFlash capture configuration")
    if get_tensor_model_parallel_rank() != 0:
        return None
    pool = Pool(_Slot(torch, len(layers), width) for _ in range(CAPACITY))
    # Only on the engine's private network, never publish this port.
    endpoint = server(pool, (host, 8002))
    threading.Thread(target=endpoint.serve_forever, daemon=True, name="df5-reader").start()

    def submit(ticket, prompt, states, row):
        if valid_rows(states, row, torch.bfloat16, len(layers), width):
            pool.put(ticket, prompt, states, row)

    return Recorder(submit)
