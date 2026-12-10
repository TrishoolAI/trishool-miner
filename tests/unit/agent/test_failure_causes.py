"""Every code the box can put in `status.error_code` has a row in the shared failure-cause table
(box state vectors, design §6): a code with no row counts as `trust` and the box never comes back
as itself, so a missing row must be a decision, never an accident. The codes are read from the
source, so a new one fails here until it has a row (or is listed below while the row is asked
for)."""

import re
from pathlib import Path

from tests.unit.box_state_overlay import box_state

ROOT = Path(__file__).resolve().parents[3]
AGENT = ROOT / "src" / "trishool_miner" / "agent"
_RAISED = re.compile(r'\b(?:WeightsError|EngineError|AttestError)\(\s*"([a-z0-9_]+)"')
_SET = re.compile(r'(?:\berror_code=|\b_failure = |\berror=|^FAULT_[A-Z_]+ = )"([a-z0-9_]+)"', re.M)
# Built from f"{answer}_timeout" for the two re-asks.
_FORMATTED = {"hf_ticket_timeout", "weights_urls_timeout"}
# Codes a status can carry that are not failure causes: the delete check's reasons travel with
# the step `delete_verify_failed` while the load goes on (folder_still_there also fails the load
# as `delete_failed`).
_NOT_CAUSES = {"freed_less_than_expected"}

# Asked for in the scratchpad (10 Dec 02:25 UTC): no row yet, so the platform treats them as
# trust. Remove each one as its row lands; a code added here needs the same ask.
ASKED_FOR = {
    "bad_challenge",
    "bad_manifest",
    "bad_manifest_sig",
    "challenge_expired",
    "challenge_reused",
    "chunk_corrupt",
    "crash_loop",
    "dstack_bad_response",
    "dstack_unavailable",
    "emit_event_unavailable",
    "engine_control_unwritable",
    "engine_not_started",
    "engine_setting_not_allowed",
    "engine_stop_timeout",
    "gpu_broken",
    "gpu_gone",
    "host_facts_unavailable",
    "image_digest_missing",
    "key_unwrap_failed",
    "loop_frozen",
    "no_boot_gpu_evidence",
    "no_gpus",
    "no_prover",
    "private_needs_tee",
    "reboot_limited",
    "report_data_mismatch",
    "ticket_unwrap_failed",
    "urls_unwrap_failed",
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


def test_every_code_the_box_can_send_has_a_failure_cause_row_or_is_asked_for() -> None:
    assert codes_in_code() - rows() == ASKED_FOR


def test_the_scan_sees_the_codes_it_must() -> None:
    found = codes_in_code()

    assert {"disk_full", "engine_crash", "weights_mismatch", "load_interrupted"} <= found
    assert {"gpu_gone", "hf_ticket_timeout", "spawn_failed"} <= found
