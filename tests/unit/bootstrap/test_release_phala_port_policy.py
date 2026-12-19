"""BX-29 (18 Dec 2026): on Phala Cloud the gateway forwards only dstack's guest agent port (8090),
never port 22. The render writes `phala.toml` next to the compose, and `phala deploy` run from
that folder sends its `[port_policy]` on create and on update."""

import json
import tomllib
from pathlib import Path

from tests.unit.bootstrap.test_release import values
from trishool_miner.bootstrap import release as rel


def _render(tmp_path: Path) -> Path:
    vf = tmp_path / "v.json"
    vf.write_text(json.dumps(values()))
    out = tmp_path / "out"
    assert rel.main(["render", "--values", str(vf), "--out", str(out)]) == 0
    return out


def test_the_render_writes_a_phala_port_policy_that_forwards_only_8090(tmp_path: Path) -> None:
    policy = tomllib.loads((_render(tmp_path) / "phala.toml").read_text())["port_policy"]
    assert policy == {"restrict_mode": True, "ports": [{"port": 8090, "pp": False}]}


def test_port_22_is_never_forwarded(tmp_path: Path) -> None:
    policy = tomllib.loads((_render(tmp_path) / "phala.toml").read_text())["port_policy"]
    assert 22 not in {entry["port"] for entry in policy["ports"]}
    # restrict_mode false would forward every port, 22 included, whatever the list says.
    assert policy["restrict_mode"] is True


def test_the_toml_says_what_the_measured_policy_will_be() -> None:
    """Phala measures port_policy into the app-compose as JSON; the TOML is the same policy."""
    assert tomllib.loads(rel.PHALA_TOML)["port_policy"] == rel.PHALA_PORT_POLICY


def test_the_dstack_app_compose_is_unchanged(tmp_path: Path) -> None:
    """Our own dstack hosts have no Phala gateway: the measured app-compose (and its hash) gains
    no port_policy from BX-29."""
    out = _render(tmp_path)
    assert "port_policy" not in json.loads((out / "app-compose.json").read_bytes())
