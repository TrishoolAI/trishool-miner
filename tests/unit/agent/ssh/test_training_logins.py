"""Which key each training session logged in with, read from the training sshd's log (training
design §7.1, Cut access at the box). The log lives in the training user's container, so the
agent trusts it only to keep a session open: a session it cannot place is treated as cut."""

from pathlib import Path

from trishool_miner.agent.ssh.training_logins import SshdLogins, sessions_to_cut

FP_ADA = "SHA256:" + "a" * 43
FP_BO = "SHA256:" + "b" * 43


def _accepted(port: int, fingerprint: str) -> str:
    return (
        f"sshd-session[41]: Accepted publickey for trainer from 172.20.0.3 port {port} ssh2: "
        f"ED25519 {fingerprint}\n"
    )


def test_a_login_line_maps_its_port_to_its_key(tmp_path: Path) -> None:
    log = tmp_path / "sshd.log"
    log.write_text("sshd[1]: Server listening on 0.0.0.0 port 2222.\n" + _accepted(50001, FP_ADA))

    logins = SshdLogins(log)

    assert logins.by_port() == {50001: FP_ADA}


def test_lines_added_later_are_read_too(tmp_path: Path) -> None:
    log = tmp_path / "sshd.log"
    log.write_text(_accepted(50001, FP_ADA))
    logins = SshdLogins(log)
    logins.by_port()

    with log.open("a") as handle:
        handle.write(_accepted(50002, FP_BO))

    assert logins.by_port() == {50001: FP_ADA, 50002: FP_BO}


def test_a_port_used_again_takes_its_newest_login(tmp_path: Path) -> None:
    log = tmp_path / "sshd.log"
    log.write_text(_accepted(50001, FP_ADA) + _accepted(50001, FP_BO))

    assert SshdLogins(log).by_port() == {50001: FP_BO}


def test_a_missing_log_places_no_session(tmp_path: Path) -> None:
    assert SshdLogins(tmp_path / "absent.log").by_port() == {}


def test_a_log_that_shrank_is_read_again_from_the_start(tmp_path: Path) -> None:
    log = tmp_path / "sshd.log"
    log.write_text(_accepted(50001, FP_ADA) + _accepted(50002, FP_ADA))
    logins = SshdLogins(log)
    logins.by_port()

    log.write_text(_accepted(50003, FP_BO))

    assert logins.by_port()[50003] == FP_BO


def test_only_sessions_on_a_key_still_allowed_are_kept() -> None:
    ports = {"s-ada": 50001, "s-bo": 50002, "s-unknown": 50003, "s-no-port": None}
    logins = {50001: FP_ADA, 50002: FP_BO}

    cut = sessions_to_cut(ports, logins, allowed={FP_BO})

    assert cut == ["s-ada", "s-unknown", "s-no-port"]
