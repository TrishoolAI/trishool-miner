"""Exercise the worker without CUDA or a vLLM dependency on the host."""

from types import SimpleNamespace

import pytest

from trishool_miner.agent.engine import dflash_capture as df

TICKET = "abc1" * 8


def batch(computed=4):
    return SimpleNamespace(
        req_ids=["other", "marked", "decode"],
        is_prefilling_np=[True, True, False],
        prefill_len_np=[3, 9, 62],
        num_computed_prefill_tokens_np=[0, computed, 62],
        num_scheduled_tokens=[3, 5, 6],
        query_start_loc_np=[0, 3, 8, 14, 16],
        num_tokens=14,
    )


def test_only_terminal_prompt_row_in_interleaved_batch():
    hits = []
    recorder = df.Recorder(lambda *args: hits.append(args))
    recorder.arm("marked", TICKET, 9)
    recorder.snapshot(batch(0), object())
    assert not hits and recorder.pending
    states = object()
    recorder.snapshot(batch(), states)
    assert hits == [(TICKET, 9, states, 7)]
    assert not recorder.pending
    recorder.snapshot(batch(), object())
    assert len(hits) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("num_tokens", 7),
        ("num_computed_prefill_tokens_np", [0, 5, 62]),
        ("prefill_len_np", [3, 10, 62]),
        ("is_prefilling_np", [True, False, False]),
        ("query_start_loc_np", [0, 3, 9, 14]),
        ("req_ids", ["other", "another", "decode"]),
    ],
)
def test_ambiguous_or_other_rows_skipped(field, value):
    recorder = df.Recorder(lambda *_: pytest.fail("wrong row"))
    recorder.arm("marked", TICKET, 9)
    b = batch()
    setattr(b, field, value)
    recorder.snapshot(b, object())
    recorder.forget("marked")
    assert not recorder.pending


def test_bounded_pending_and_cancel():
    recorder = df.Recorder(lambda *_: pytest.fail("cancelled"))
    recorder.arm("marked", "bad", 9)
    recorder.arm("marked", TICKET, 0)
    assert not recorder.pending
    for i in range(25):
        recorder.arm(str(i), TICKET, 9)
    assert len(recorder.pending) == df.CAPACITY
    for i in range(25):
        recorder.forget(str(i))
    recorder.snapshot(batch(), object())
    assert not recorder.pending


class Slot:
    ready = False
    cleared = False

    def copy(self, layers, row):
        self.row = row
        self.layers = layers

    def complete(self):
        return self.ready

    def take_bytes(self):
        assert self.ready
        return b"vector"

    def clear(self):
        self.cleared = True


def test_one_use_delayed_copy_exhaustion_and_expiry():
    slot = Slot()
    pool = df.Pool([slot])
    pool.put(TICKET, 9, "layers", 7)
    pool.put("b" * 32, 5, "bad", 2)
    assert (slot.row, slot.layers) == (7, "layers")
    assert pool.take(TICKET) is None
    assert not slot.cleared
    slot.ready = True
    assert pool.take("b" * 32) is None
    assert pool.take(TICKET) == (9, b"vector")
    assert slot.cleared
    assert pool.take(TICKET) is None
    slot.cleared = False
    pool.put(TICKET, 9, "layers", 7)
    pool.reap(float("inf"))
    assert slot.cleared
    assert pool.take(TICKET) is None


def test_validate_existing_outputs():
    layer = SimpleNamespace(dtype="bf", is_cuda=True, ndim=2, shape=(8, 6144))
    assert df.valid_rows([layer] * 5, 7, "bf")
    assert not df.valid_rows([layer] * 4, 7, "bf")
    assert not df.valid_rows([layer] * 5, 8, "bf")
    assert not df.valid_rows([layer] * 5, -1, "bf")
    assert not df.valid_rows([layer] * 5, 7, "fp")
    assert not df.valid_rows(None, 7, "bf")
    layer.shape = (12, 1536)
    assert not df.valid_rows([layer] * 5, 7, "bf")


def test_private_one_shot_http():
    import http.client
    import threading

    slot = Slot()
    slot.ready = True
    pool = df.Pool([slot])
    pool.put(TICKET, 9, "layers", 7)
    with df.server(pool, ("127.0.0.1", 0)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for value, status in [("bad", 404), ("b" * 32, 404), (TICKET, 200), (TICKET, 404)]:
                c = http.client.HTTPConnection(*server.server_address, timeout=2)
                c.request("POST", "/take", value)
                r = c.getresponse()
                assert r.status == status
                data = r.read()
                if status == 200:
                    assert r.getheader("x-prompt-tokens") == "9"
                    assert data == b"vector"
                c.close()
        finally:
            server.shutdown()
            thread.join()


def test_nonzero_rank_and_changed_layer_order_never_copy(monkeypatch):
    import sys

    def fail(*args, **kwargs):
        pytest.fail("allocated a buffer")

    decoder = SimpleNamespace(aux_hidden_state_layers=df.LAYERS)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(empty=fail))
    monkeypatch.setitem(
        sys.modules, "vllm.distributed", SimpleNamespace(get_tensor_model_parallel_rank=lambda: 1)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.interfaces",
        SimpleNamespace(get_eagle_decoder=lambda _: decoder),
    )
    runner = SimpleNamespace(
        model=object(),
        speculative_config=SimpleNamespace(method="dflash", enable_adaptive_verification=False),
        parallel_config=SimpleNamespace(tensor_parallel_size=4, data_parallel_size=1),
        use_pp=False,
        pcp_manager=None,
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
    )
    assert df.create_recorder(runner) is None
    decoder.aux_hidden_state_layers = df.LAYERS[::-1]
    with pytest.raises(RuntimeError):
        df.create_recorder(runner)


def test_a_fault_turns_capture_off_and_never_reaches_the_runner(capsys):
    def broken(*_):
        raise MemoryError("prompt text")

    recorder = df.Recorder(broken)
    recorder.arm("marked", TICKET, 9)
    recorder.snapshot(batch(), object())  # shares its batch with two ordinary requests
    assert recorder.is_off and not recorder.pending
    recorder.arm("marked", TICKET, 9)
    assert not recorder.pending
    recorder.is_off = False
    recorder.pending["marked"] = (TICKET, 9)
    recorder.snapshot(SimpleNamespace(), object())  # a batch of another shape
    assert recorder.is_off
    out = capsys.readouterr().err
    assert "MemoryError" in out and "prompt text" not in out and TICKET not in out


def test_a_failed_copy_retires_its_buffer():
    class Broken(Slot):
        def copy(self, layers, row):
            raise RuntimeError("cuda")

    pool = df.Pool([Broken()])
    with pytest.raises(RuntimeError):
        pool.put(TICKET, 9, "layers", 7)
    assert len(pool.retired) == 1 and pool.free.empty() and pool.ready.empty()


def test_a_second_capture_of_one_ticket_keeps_the_newer_and_frees_the_older():
    """A request preempted with its first token in flight runs its prompt twice."""
    older, newer = Slot(), Slot()
    older.ready = newer.ready = True
    pool = df.Pool([older, newer])
    pool.put(TICKET, 9, "first", 7)
    pool.put(TICKET, 9, "second", 3)
    assert pool.take(TICKET) == (9, b"vector")
    assert older.cleared and newer.cleared
    assert pool.free.qsize() == 2 and not pool.waiting and not pool.replaced


def test_a_preempted_request_with_tokens_already_made_is_not_captured_at_the_wrong_place():
    recorder = df.Recorder(lambda *_: pytest.fail("wrong position"))
    recorder.arm("marked", TICKET, 9)
    b = batch(computed=0)
    b.prefill_len_np = [3, 12, 62]  # prompt 9 plus 3 generated tokens
    b.num_scheduled_tokens = [3, 12, 6]
    b.query_start_loc_np = [0, 3, 15, 21]
    b.num_tokens = 21
    recorder.snapshot(b, object())
    assert not recorder.pending


def test_another_models_shape():
    layer = SimpleNamespace(dtype="bf", is_cuda=True, ndim=2, shape=(8, 4096))
    assert df.valid_rows([layer] * 5, 7, "bf", 5, 4096)
    assert not df.valid_rows([layer] * 5, 7, "bf")
