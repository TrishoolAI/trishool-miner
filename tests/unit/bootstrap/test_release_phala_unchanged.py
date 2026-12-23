"""The own-host release changes of 23 Dec (no pre-launch script, data-init always on) leave every
Phala render byte for byte as it was: the create body `phala-provision` sends is pinned here, as
miner dev 0cf29a3 rendered it, for the reference box's values and two dev value sets."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.bootstrap import release_phala as phala

from .test_release import rel, values
from .test_release_phala_reference import REFERENCE_VALUES

PINNED = {
    "reference": "cd0a0d7745bd8536a8b89768ef89264f0fff428b14fadc9c90422225903b6e68",
    "dev_values": "2767e168e2c589c08b4e5a4545f0d6bf77cd29c8302c083e31a98f9cee154993",
    "dev_cpu": "2bd7a72ffb6d6bb41c8edc6083b33952ac055a557491d7a0cc3f2b32d5c22b97",
}


def cases() -> dict[str, dict[str, Any]]:
    return {
        "reference": REFERENCE_VALUES,
        "dev_values": values(DATA_INIT=True),
        "dev_cpu": values(DATA_INIT=True, GPU=False),
    }


@pytest.mark.parametrize("name", sorted(PINNED))
def test_the_phala_create_body_is_byte_identical(tmp_path: Path, name: str) -> None:
    out = tmp_path / "out"
    rel.write_release(
        cases()[name], out, allow_tags=True, host="phala", release_day=date(2026, 12, 16)
    )
    body = phala.create_body(out, "box", "b300.4g", "dstack-0.6.7", 2048)

    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(text.encode()).hexdigest() == PINNED[name]
