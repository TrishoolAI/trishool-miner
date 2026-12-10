"""GPU XIDs for the heartbeat: NVML XID events (a fake event stream), the kernel-log fallback,
the box reduction (worst GPU's latest XID), and that nothing is reported while no source works."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from trishool_miner.agent.xid import XidWatcher, severity


class NVMLError(Exception):
    def __init__(self, value: int) -> None:
        super().__init__(value)
        self.value = value


@dataclass
class Event:
    device: int
    eventType: int  # noqa: N815 (NVML's field name)
    eventData: int  # noqa: N815


class FakeNvml:
    """nvidia-ml-py's event calls; `wait` hands out queued events, then times out until the
    watcher is stopped (the test stops it when the queue is empty)."""

    NVMLError = NVMLError
    NVML_ERROR_TIMEOUT = 10
    NVML_ERROR_NOT_SUPPORTED = 3
    nvmlEventTypeXidCriticalError = 0x8  # noqa: N815 (NVML's name)
    nvmlEventTypeSingleBitEccError = 0x1  # noqa: N815

    def __init__(self, gpus: int, events: list[Event], register_fails: bool = False) -> None:
        self.gpus, self.events, self.register_fails = gpus, list(events), register_fails
        self.registered: list[int] = []
        self.freed = False
        self.watcher: XidWatcher | None = None

    def nvmlInit(self) -> None:  # noqa: N802
        return None

    def nvmlDeviceGetCount(self) -> int:  # noqa: N802
        return self.gpus

    def nvmlDeviceGetHandleByIndex(self, i: int) -> int:  # noqa: N802
        return i

    def nvmlDeviceGetIndex(self, handle: int) -> int:  # noqa: N802
        return handle

    def nvmlEventSetCreate(self) -> str:  # noqa: N802
        return "set"

    def nvmlDeviceRegisterEvents(self, handle: int, kinds: int, event_set: str) -> None:  # noqa: N802
        if self.register_fails:
            raise NVMLError(self.NVML_ERROR_NOT_SUPPORTED)
        self.registered.append(handle)

    def nvmlEventSetWait_v2(self, event_set: str, timeout_ms: int) -> Event:  # noqa: N802
        if self.events:
            return self.events.pop(0)
        assert self.watcher is not None
        self.watcher.stop()
        raise NVMLError(self.NVML_ERROR_TIMEOUT)

    def nvmlEventSetFree(self, event_set: str) -> None:  # noqa: N802
        self.freed = True


def watch(nv: FakeNvml, kmsg: list[str] | None = None) -> XidWatcher:
    def open_kmsg() -> list[str]:
        if kmsg is None:
            raise PermissionError("no /dev/kmsg here")
        return kmsg

    w = XidWatcher(nv, open_kmsg)
    nv.watcher = w
    w.run()
    return w


XID = FakeNvml.nvmlEventTypeXidCriticalError


def test_nvml_xid_events_give_the_count_and_the_worst_gpus_last_xid() -> None:
    nv = FakeNvml(
        2,
        [Event(0, XID, 13), Event(1, XID, 79), Event(0, XID, 31), Event(1, 0x1, 0)],
    )

    w = watch(nv)

    assert w.source == "nvml" and nv.registered == [0, 1] and nv.freed
    assert w.snapshot() == {"gpu_xid_errors": 3, "gpu_xid_last": 79}


def test_a_later_xid_on_the_same_gpu_replaces_its_last() -> None:
    w = watch(FakeNvml(1, [Event(0, XID, 79), Event(0, XID, 13)]))

    assert w.snapshot() == {"gpu_xid_errors": 2, "gpu_xid_last": 13}


def test_between_gpus_of_equal_severity_the_most_recent_wins() -> None:
    w = watch(FakeNvml(2, [Event(0, XID, 48), Event(1, XID, 95)]))

    assert w.snapshot()["gpu_xid_last"] == 95


def test_no_xid_yet_is_zero_once_a_source_works() -> None:
    assert watch(FakeNvml(2, [])).snapshot() == {"gpu_xid_errors": 0, "gpu_xid_last": 0}


KMSG = [
    "6,1001,5000000,-;nvidia 0000:3b:00.0: enabling device\n",
    "3,1002,6000000,-;NVRM: Xid (PCI:0000:3b:00): 31, pid=4242, name=python3, Ch 00000008\n",
    "3,1003,7000000,-;NVRM: Xid (PCI:0000:5e:00): 94, pid='<unknown>', Contained ECC error\n",
    "3,1004,8000000,-;NVRM: Xid (PCI:0000:3B:00): 13, Graphics Exception\n",
    "",
]


def test_without_nvml_events_the_kernel_log_is_read() -> None:
    w = watch(FakeNvml(2, [], register_fails=True), KMSG)

    assert w.source == "kmsg"
    assert w.snapshot() == {"gpu_xid_errors": 3, "gpu_xid_last": 94}


def test_the_kernel_log_keeps_only_codes_never_process_names() -> None:
    w = watch(FakeNvml(2, [], register_fails=True), KMSG)

    assert "python3" not in repr(w._gpus) and "4242" not in repr(w._gpus)


def test_with_neither_source_the_fields_are_left_out() -> None:
    w = watch(FakeNvml(2, [], register_fails=True), None)

    assert w.source == "none" and w.snapshot() == {}


def test_a_watcher_thread_that_breaks_never_raises_and_reports_nothing() -> None:
    class Broken(FakeNvml):
        def nvmlEventSetWait_v2(self, event_set: str, timeout_ms: int) -> Any:  # noqa: N802
            raise RuntimeError("driver gone")

    w = XidWatcher(Broken(1, []), lambda: [])

    w._guarded()

    assert w.source == "none" and w.snapshot() == {}


@pytest.mark.parametrize(("code", "level"), [(79, 3), (48, 3), (94, 2), (63, 2), (13, 1), (31, 1)])
def test_severity(code: int, level: int) -> None:
    assert severity(code) == level


def test_the_source_is_logged_once_when_decided(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger="trishool_miner.agent.xid")

    watch(FakeNvml(1, []))

    assert [r.getMessage() for r in caplog.records if r.getMessage() == "xid_source"] == [
        "xid_source"
    ]
    assert caplog.records[0].trishool_fields == {"source": "nvml"}  # type: ignore[attr-defined]


# ---- the engine supervisor's relay (dstack: only the root engine may read the kernel log) ------


def relay_watcher(tmp_path: Any, wait_s: float = 30.0) -> XidWatcher:
    def no_kmsg() -> list[str]:
        raise PermissionError("dmesg_restrict")

    return XidWatcher(
        FakeNvml(2, [], register_fails=True),
        no_kmsg,
        control_dir=tmp_path,
        engine_poll_s=0.01,
        engine_wait_s=wait_s,
    )


def run_until(w: XidWatcher, done: Any) -> None:
    import threading
    import time

    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not done() and time.monotonic() < deadline:
        time.sleep(0.01)
    w.stop()
    thread.join(5)


def test_the_engines_kernel_log_report_is_used_when_the_agent_cannot_read_it(
    tmp_path: Any,
) -> None:
    from trishool_miner.agent.engine import controlfile as cf

    cf.write_xid(
        tmp_path,
        "kmsg",
        {
            "0000:3b:00": {"count": 2, "last": 13, "seq": 3},
            "0000:5e:00": {"count": 1, "last": 79, "seq": 2},
        },
    )
    w = relay_watcher(tmp_path)

    run_until(w, lambda: w.source is not None)

    assert w.source == "kmsg"
    assert w.snapshot() == {"gpu_xid_errors": 3, "gpu_xid_last": 79}


def test_an_engine_that_cannot_read_the_log_either_means_none(tmp_path: Any) -> None:
    from trishool_miner.agent.engine import controlfile as cf

    cf.write_xid(tmp_path, "none", {})
    w = relay_watcher(tmp_path)

    run_until(w, lambda: w.source is not None)

    assert w.source == "none" and w.snapshot() == {}


def test_an_engine_without_the_relay_means_none_then_a_late_report_still_counts(
    tmp_path: Any,
) -> None:
    from trishool_miner.agent.engine import controlfile as cf

    w = relay_watcher(tmp_path, wait_s=0.05)
    import threading
    import time

    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while w.source is None and time.monotonic() < deadline:
        time.sleep(0.01)
    first = w.source
    cf.write_xid(tmp_path, "kmsg", {"0000:3b:00": {"count": 1, "last": 48, "seq": 1}})
    while w.source != "kmsg" and time.monotonic() < deadline:
        time.sleep(0.01)
    w.stop()
    thread.join(5)

    assert first == "none"
    assert w.snapshot() == {"gpu_xid_errors": 1, "gpu_xid_last": 48}


def test_a_hardware_fault_stays_known_after_a_milder_xid_on_the_same_gpu() -> None:
    watcher = XidWatcher()
    assert not watcher.hardware_fault()

    watcher.record("0000:01:00.0", 79)
    watcher.record("0000:01:00.0", 13)

    assert watcher.hardware_fault()


def test_application_xids_alone_are_not_a_hardware_fault() -> None:
    watcher = XidWatcher()

    watcher.record("0000:01:00.0", 13)
    watcher.record("0000:02:00.0", 31)

    assert not watcher.hardware_fault()


def test_a_hardware_fault_relayed_by_the_engine_stays_known_after_a_milder_xid(
    tmp_path: Any,
) -> None:
    """The relay rewrites the table every poll from `xid.json`, which holds only each GPU's
    last code: a fault followed by a mild XID must not vanish (design §12a)."""
    import threading
    import time

    from trishool_miner.agent.engine import controlfile as cf

    gpu = "0000:3b:00"
    cf.write_xid(tmp_path, "kmsg", {gpu: {"count": 1, "last": 79, "seq": 1}})
    w = relay_watcher(tmp_path)
    thread = threading.Thread(target=w.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while w.hardware_fault() != 79 and time.monotonic() < deadline:
        time.sleep(0.01)
    cf.write_xid(tmp_path, "kmsg", {gpu: {"count": 2, "last": 13, "seq": 2}})
    deadline = time.monotonic() + 5
    while w.snapshot().get("gpu_xid_last") != 13 and time.monotonic() < deadline:
        time.sleep(0.01)
    w.stop()
    thread.join(5)

    assert w.snapshot()["gpu_xid_last"] == 13
    assert w.hardware_fault() == 79


def test_the_first_fault_of_the_boot_stays_whatever_comes_later() -> None:
    """Vectors rev 12.1: the first §12a XID is latched; a more severe one later doesn't
    replace it."""
    watcher = XidWatcher()

    watcher.record("0000:01:00.0", 63)
    watcher.record("0000:02:00.0", 79)
    watcher.record("0000:01:00.0", 13)

    assert watcher.hardware_fault() == 63


def test_a_fault_the_engine_latched_is_known_on_the_first_poll(tmp_path: Any) -> None:
    """The engine saw 79 then 13 within one poll: its latch carries the fault."""
    from trishool_miner.agent.engine import controlfile as cf

    gpu = {"count": 2, "last": 13, "seq": 2, "fault": 79, "fault_seq": 1}
    cf.write_xid(tmp_path, "kmsg", {"0000:3b:00": gpu})
    w = relay_watcher(tmp_path)

    run_until(w, lambda: w.source is not None)

    assert w.hardware_fault() == 79


def test_the_join_reads_the_engine_s_latched_fault(tmp_path: Any) -> None:
    from trishool_miner.agent.engine import controlfile as cf
    from trishool_miner.agent.xid import first_fault_since_boot

    cf.write_xid(
        tmp_path,
        "kmsg",
        {
            "0000:3b:00": {"count": 2, "last": 13, "seq": 4, "fault": 94, "fault_seq": 3},
            "0000:5e:00": {"count": 1, "last": 13, "seq": 1},
        },
    )

    assert first_fault_since_boot(tmp_path) == 94


@pytest.mark.parametrize("fault", [-1, True, "79"])
def test_a_malformed_engine_latch_makes_the_report_unreadable(tmp_path: Any, fault: Any) -> None:
    from trishool_miner.agent.engine import controlfile as cf

    cf.write_xid(
        tmp_path, "kmsg", {"0000:3b:00": {"count": 1, "last": 79, "seq": 1, "fault": fault}}
    )

    assert cf.read_xid(tmp_path) is None
