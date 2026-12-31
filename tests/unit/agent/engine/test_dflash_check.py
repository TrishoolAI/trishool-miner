"""The GPU check's own arithmetic, so a pass on the GPU means something."""

import runpy
import struct
from pathlib import Path

CHECK = runpy.run_path(
    str(Path(__file__).resolve().parents[4] / "image" / "check_dflash_capture.py")
)


def test_bf16_is_read_as_floats():
    assert CHECK["floats"](struct.pack("<3H", 0x3F80, 0xC000, 0x0000)) == (1.0, -2.0, 0.0)


def test_one_swapped_layer_is_enough_to_tell_two_requests_apart():
    mine, other = (1.0, 0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 1.0)
    assert CHECK["scores"](mine, [mine, other], 2) == [1.0, 0.0]
