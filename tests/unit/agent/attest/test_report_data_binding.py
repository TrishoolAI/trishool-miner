import inspect

import trishool_miner.agent.attest as attest


def test_no_public_function_accepts_raw_proof_inputs() -> None:
    # `nonce` is the platform's challenge string; the digests derived from it are never inputs
    forbidden = {"report_data", "report_data64", "nonce32", "gpu_nonce"}
    for name in attest.__all__:
        obj = getattr(attest, name)
        targets = [obj]
        if inspect.isclass(obj):
            targets = [
                m for n, m in inspect.getmembers(obj, inspect.isfunction) if not n.startswith("_")
            ] + [obj.__init__]
        for fn in targets:
            if callable(fn):
                assert not forbidden & set(inspect.signature(fn).parameters), name


def test_dstack_client_not_exported() -> None:
    assert not hasattr(attest, "DstackClient")
    assert "DstackClient" not in attest.__all__
