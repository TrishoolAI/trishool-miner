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
