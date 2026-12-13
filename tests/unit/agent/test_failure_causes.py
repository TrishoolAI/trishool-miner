"""Every code the box can put in `status.error_code` has a row in the shared failure-cause table
(box state vectors, design §6): a code with no row counts as `trust` and the box never comes back
as itself, so a missing row must be a decision, never an accident. The codes are read from the
source, so a new one fails here until it has a row in both repos (rollout order, R8)."""

import re
from pathlib import Path

from tests.unit.box_state_overlay import box_state

ROOT = Path(__file__).resolve().parents[3]
AGENT = ROOT / "src" / "trishool_miner" / "agent"
_RAISED = re.compile(r'\b(?:WeightsError|EngineError|AttestError)\(\s*"([a-z0-9_]+)"')
_SET = re.compile(r'(?:\berror_code=|\b_failure = |\berror=|^FAULT_[A-Z_]+ = )"([a-z0-9_]+)"', re.M)
# Built from f"{answer}_timeout" for the two re-asks.
_FORMATTED = {"hf_ticket_timeout", "weights_urls_timeout"}
# Codes the scan finds that never reach a status: the delete check's reason travels with the step
# `delete_verify_failed` while the load goes on; chunk_corrupt is turned into a retry inside the
# loader; emit_event_unavailable is only logged (the weights event is extra evidence).
_NOT_CAUSES = {"freed_less_than_expected", "chunk_corrupt", "emit_event_unavailable"}


# Rows asked of the Platform chat and not landed yet (rollout order R8: the box must not ship
# before them). The PPCIe proof's codes (G1 option A, 9 Dec) still need their rows and class.
ASKED_FOR: set[str] = {
    "attest_gpu_unavailable",
    "nvattest_unavailable",
    "ppcie_gpu_evidence_bad",
    "ppcie_switch_evidence_bad",
}


def codes_in_code() -> set[str]:
    found = set(_FORMATTED)
    for source in sorted(AGENT.rglob("*.py")):
        text = source.read_text()
        found |= set(_RAISED.findall(text)) | set(_SET.findall(text))
    found.add("engine_setting_not_allowed")  # allowlist.NOT_ALLOWED
    return found - _NOT_CAUSES


def rows() -> set[str]:
    return {row["code"] for row in box_state()["failure_causes"]["rows"]}


def test_every_code_the_box_can_send_has_a_failure_cause_row() -> None:
    assert codes_in_code() - rows() == ASKED_FOR


def test_the_scan_sees_the_codes_it_must() -> None:
    found = codes_in_code()

    assert {"disk_full", "engine_crash", "weights_mismatch", "load_interrupted"} <= found
    assert {"gpu_gone", "hf_ticket_timeout", "spawn_failed"} <= found
