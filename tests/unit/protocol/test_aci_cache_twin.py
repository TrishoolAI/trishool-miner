"""The cache block lives only in trishool-receipt v2. The Phala-format ACI receipt of the same
request keeps exactly Phala's fields (no `cache` anywhere), still names its v2 twin by hash, and
passes Phala's own verifier (@phala/aci-verifier verifyReceipt) when that is installed:
ACI_VERIFIER_NODE_PATH=<dir>/node_modules after `npm i --prefix <dir> @phala/aci-verifier@0.11.1`.
The aci/1 attestation report is not made from receipts, so the cache block cannot reach it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.support.aci_sdk.fake_box import main
from trishool_miner.protocol.aci_receipt import receipt_sha256

VERIFY = Path(__file__).parents[2] / "support" / "aci_sdk" / "verify.mjs"
ACI_FIELDS = {
    "api_version",
    "chat_id",
    "endpoint",
    "event_log",
    "key_id",
    "method",
    "model",
    "receipt_id",
    "served_at",
    "signature",
    "workload_keyset_digest",
}


@pytest.fixture(scope="module")
def box() -> dict[str, Any]:
    import asyncio

    return asyncio.run(main())


def test_the_v2_twin_has_the_cache_block_and_the_aci_receipt_has_none(box: dict) -> None:
    aci = box["receipt"]

    assert box["v2_receipt"]["cache"] == {"salted": True, "scope": "account"}
    assert set(aci) == ACI_FIELDS
    assert "cache" not in json.dumps(aci)
    twin = next(e for e in aci["event_log"] if e["type"] == "trishool.receipt_v2")
    assert twin["receipt_sha256"] == receipt_sha256(box["v2_receipt"])


@pytest.mark.skipif(
    not (os.environ.get("ACI_VERIFIER_NODE_PATH") and shutil.which("node")),
    reason="Phala's verifier not installed (set ACI_VERIFIER_NODE_PATH)",
)
def test_phalas_verifier_passes_the_aci_receipt_of_a_cache_salted_request(
    box: dict, tmp_path: Path
) -> None:
    out = tmp_path / "box.json"
    out.write_text(json.dumps(box))

    node = shutil.which("node")
    assert node is not None
    # Our own script and file, with a fixed argument list: no outside input reaches the command.
    run = subprocess.run(  # noqa: S603
        [node, str(VERIFY), "file", str(out)],
        env={**os.environ, "NODE_PATH": os.environ["ACI_VERIFIER_NODE_PATH"]},
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert "PASS verifyReceipt.signature" in run.stdout
    assert run.stdout.strip().endswith("ALL PASS")
