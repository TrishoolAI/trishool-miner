"""`launcher.tool sign` prints one line of strict JSON that the launcher obeys, so the Team
Console's paste box (website #258) and the tool agree on the format (H100 hand test, 16 Dec)."""

import json
import time
from pathlib import Path

import pytest

from trishool_miner.launcher import tool
from trishool_miner.launcher.orders import check_order

LAUNCHER_ID = "launcher-314c781a8a1ea622"


def test_sign_prints_one_line_of_strict_json_the_launcher_obeys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key_file = tmp_path / "order.key"
    tool.main(["keygen", "--out", str(key_file)])
    public = capsys.readouterr().out.strip()

    sign = ["sign", "--key", str(key_file), "--kind", "training_open", "--seq", "2"]
    tool.main([*sign, "--to", LAUNCHER_ID, "--ttl-s", "600"])
    out = capsys.readouterr().out

    assert out.endswith("\n") and out.count("\n") == 1
    line = out.strip()
    assert line.startswith("{") and line.endswith("}") and "'" not in line
    signed = json.loads(line)
    assert list(signed) == ["kind", "seq", "to", "expires_at", "sig"]
    now_ms = int(time.time() * 1000)
    assert check_order(signed, (public,), LAUNCHER_ID, last_seq=1, now_ms=now_ms) == {
        "kind": "training_open",
        "seq": 2,
        "to": LAUNCHER_ID,
        "expires_at": signed["expires_at"],
    }
