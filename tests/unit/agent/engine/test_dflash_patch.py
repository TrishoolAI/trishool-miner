"""Integration contract with the image's model runner. No GPU dependencies."""

import pickle
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from trishool_miner.agent.engine import dflash_capture as df

PATCH = Path(__file__).resolve().parents[4] / "image" / "patch_dflash_capture.py"

SCHEDULER = """
from dataclasses import dataclass
@dataclass
class NewRequestData:
    req_id: str
    prompt_len: int
    @classmethod
    def from_request(cls, request):
        return cls(request.request_id, 2)
"""

RUNNER = """
class GPUModelRunner:
    def __init__(self):
        self.use_aux_hidden_state_outputs = False
        self.model_state = self
        self.adaptive_verification = None
    def load_model(self):
        set_eagle3_aux_hidden_state_layers(self.model, self.speculative_config, self.use_pp)
    def _remove_request(self, req_id):
        self.model_state.remove_request(req_id)
    def remove_request(self, req_id):
        pass
    def add_requests(self, scheduler_output):
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            self._remove_request(req_id)
            prompt_len = new_req_data.prompt_len
    def sample_tokens(self, input_batch, aux_hidden_states, hidden_states):
        draft_hidden_states = hidden_states
        return draft_hidden_states
"""


def test_patch_transports_ticket_and_skips_ordinary_batches(tmp_path):
    patch = runpy.run_path(str(PATCH))
    source = patch["scheduler"](SCHEDULER) + patch["worker"](RUNNER)
    path = tmp_path / "fixture.py"
    path.write_text(source)
    fixture = runpy.run_path(str(path), run_name="fixture")
    runner = fixture["GPUModelRunner"]()
    hits = []
    runner._df5 = df.Recorder(lambda *args: hits.append(args))

    def add(salt):
        item = fixture["NewRequestData"].from_request(
            SimpleNamespace(request_id="r", cache_salt=salt)
        )
        # Mirror worker state transfer. Ordinary requests have no added field.
        state = pickle.loads(pickle.dumps(vars(item)))  # noqa: S301
        runner.add_requests(SimpleNamespace(scheduled_new_reqs=[SimpleNamespace(**state)]))
        return state

    assert set(add("0" * 64)) == {"req_id", "prompt_len"}
    assert not runner._df5.pending
    assert runner.sample_tokens(object(), object(), 1) == 1
    add("df5:bad")
    assert not runner._df5.pending
    add("df5:" + "0" * 32)
    assert runner._df5.pending
    runner.sample_tokens(SimpleNamespace(has_prefill=False), object(), 1)
    assert not hits
    batch = SimpleNamespace(
        has_prefill=True,
        req_ids=["r"],
        num_tokens=2,
        num_computed_prefill_tokens_np=[0],
        prefill_len_np=[2],
        num_scheduled_tokens=[2],
        is_prefilling_np=[True],
        query_start_loc_np=[0, 2],
    )
    assert runner.sample_tokens(batch, "aux", 1) == 1
    assert hits == [("0" * 32, 2, "aux", 1)]
    add("df5:" + "0" * 32)
    runner._remove_request("r")
    assert not runner._df5.pending


def test_unsupported_source_aborts_build():
    patch = runpy.run_path(str(PATCH))
    with pytest.raises(ValueError):
        patch["worker"](RUNNER.replace("draft_hidden_states", "moved"))
    with pytest.raises(ValueError):
        patch["worker"](patch["worker"](RUNNER))
    with pytest.raises(ValueError):
        patch["scheduler"](SCHEDULER.replace("return cls", "return unknown"))


def test_network_scope_is_an_image_choice():
    patch = runpy.run_path(str(PATCH))
    assert "create_recorder(self, '127.0.0.1')" in patch["worker"](RUNNER)
    assert "create_recorder(self, '0.0.0.0')" in patch["worker"](RUNNER, "box")
    with pytest.raises(ValueError):
        patch["worker"](RUNNER, "arbitrary")


def test_shape_is_glm54_unless_the_image_names_another():
    patch = runpy.run_path(str(PATCH))
    assert patch["shape_of"]("") is None
    shape = patch["shape_of"]("2,10,18,26,34:4096:1")
    assert (
        "create_recorder(self, '127.0.0.1', layers=(2, 10, 18, 26, 34), width=4096, tp=1)"
        in patch["worker"](RUNNER, shape=shape)
    )
    for bad in ("1,2", "a:1:1", "1:0:1", "1:1:0"):
        with pytest.raises(ValueError):
            patch["shape_of"](bad)
