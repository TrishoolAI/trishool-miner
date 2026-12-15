"""A GPU in hello.declared and evidence.gpu_inventory: `multi_gpu_mode` is sent only when the
box knows it, so a hub from before it (which refuses unknown keys) still takes the box."""

from trishool_miner.protocol.objects import Hardware

GPU = {"index": 0, "name": "NVIDIA H200", "uuid": "GPU-0", "memory_mib": 143771, "cc_mode": "on"}


def test_an_unknown_multi_gpu_mode_is_left_out_of_the_wire() -> None:
    assert Hardware.model_validate(GPU).model_dump(mode="json") == GPU


def test_a_known_multi_gpu_mode_is_sent() -> None:
    gpu = GPU | {"multi_gpu_mode": "Protected PCIe"}

    assert Hardware.model_validate(gpu).model_dump(mode="json") == gpu
