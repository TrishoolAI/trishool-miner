"""The own-host release changes of 23 Dec (no pre-launch script, data-init always on) leave every
Phala render byte for byte as it was: the create body `phala-provision` sends is pinned here, as
miner dev 0cf29a3 rendered it, for the reference box's values and two dev value sets. That render
had Phala's gateway on; it is now off by default, so the pins hold with `gateway=True`, and the
default body differs from them in `gateway_enabled` only. Since 23 Dec the request also carries
`pre_launch_script: ""` (without it Phala adds its default script); taking that one key out gives
the pinned bytes back, and the full body is pinned too."""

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

# As miner dev 0cf29a3 rendered it, before the empty pre-launch script was sent.
PINNED = {
    "reference": "cd0a0d7745bd8536a8b89768ef89264f0fff428b14fadc9c90422225903b6e68",
    "dev_values": "2767e168e2c589c08b4e5a4545f0d6bf77cd29c8302c083e31a98f9cee154993",
    "dev_cpu": "2bd7a72ffb6d6bb41c8edc6083b33952ac055a557491d7a0cc3f2b32d5c22b97",
}


# With `pre_launch_script: ""` (the only change from PINNED).
PINNED_NOW = {
    "reference": "35261dea2f2870acc65788c2ee2177e0bc88a780d5c3bd4ac3a603d2745f9d15",
    "dev_values": "782933384a3077df37f20b315c159190840df1ef780546ab114efb623789710a",
    "dev_cpu": "e00e95f26fbeb5ccfe14a89aed67266ec580fb17f1ca6e87999892b4c56981c5",
}


def cases() -> dict[str, dict[str, Any]]:
    return {
        "reference": REFERENCE_VALUES,
        "dev_values": values(DATA_INIT=True),
        "dev_cpu": values(DATA_INIT=True, GPU=False),
    }


def _body(tmp_path: Path, name: str, gateway: bool = False) -> dict[str, Any]:
    out = tmp_path / "out"
    if not out.exists():
        rel.write_release(
            cases()[name], out, allow_tags=True, host="phala", release_day=date(2026, 12, 16)
        )
    return phala.create_body(out, "box", "b300.4g", "dstack-0.6.7", 2048, gateway=gateway)


@pytest.mark.parametrize("name", sorted(PINNED))
def test_the_phala_create_body_is_byte_identical(tmp_path: Path, name: str) -> None:
    body = _body(tmp_path, name, gateway=True)

    assert _hash(body) == PINNED_NOW[name]
    assert body["compose_file"].pop("pre_launch_script") == ""
    assert _hash(body) == PINNED[name]


def _hash(body: dict[str, Any]) -> str:
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("name", sorted(PINNED))
def test_the_default_body_differs_only_in_the_gateway(tmp_path: Path, name: str) -> None:
    on = _body(tmp_path, name, gateway=True)
    off = _body(tmp_path, name)

    assert off["compose_file"]["gateway_enabled"] is False
    on["compose_file"]["gateway_enabled"] = False
    assert off == on
