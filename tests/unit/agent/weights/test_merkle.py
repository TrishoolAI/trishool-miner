"""Weights manifest v1: the Merkle root (golden cases worked by hand) and the refusals of a
malformed `weights` block. The platform's shared vectors are checked when they are copied in."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from trishool_miner.agent.weights import WeightsError, merkle_root, validate_weights
from trishool_miner.agent.weights.merkle import EXCLUDED_PATHS, LEAF_PREFIX, leaf_hash
from trishool_miner.protocol.objects import WeightsSpec

from .hf_fake import COMMIT, REPO

VECTORS = Path(__file__).parents[3] / "vectors" / "weights_manifest_v1.json"
A, B, C = (hashlib.sha256(x).hexdigest() for x in (b"a", b"b", b"c"))
FA, FB = {"path": "a", "size": 1, "sha256": A}, {"path": "b", "size": 1, "sha256": B}


def h(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def test_a_leaf_binds_the_path_and_the_file_hash() -> None:
    expected = h(b"trishool-weights-v1\x00config.json\x00" + bytes.fromhex(A))

    assert leaf_hash("config.json", A) == expected


def test_one_file_root_is_its_leaf() -> None:
    assert merkle_root([("a", A)]) == leaf_hash("a", A).hex()


def test_two_files_root_hashes_the_pair() -> None:
    expected = h(leaf_hash("a", A) + leaf_hash("b", B)).hex()

    assert merkle_root([("a", A), ("b", B)]) == expected


def test_an_odd_node_is_promoted_not_duplicated() -> None:
    pair = h(leaf_hash("a", A) + leaf_hash("b", B))
    expected = h(pair + leaf_hash("c", C)).hex()

    assert merkle_root([("a", A), ("b", B), ("c", C)]) == expected


def test_seven_files_promote_at_two_levels() -> None:
    leaves = [leaf_hash(str(i), A) for i in range(7)]
    level1 = [h(leaves[0] + leaves[1]), h(leaves[2] + leaves[3]), h(leaves[4] + leaves[5])]
    level2 = [h(level1[0] + level1[1]), h(level1[2] + leaves[6])]
    expected = h(level2[0] + level2[1]).hex()

    assert merkle_root([(str(i), A) for i in range(7)]) == expected


def test_a_unicode_path_is_hashed_as_utf8() -> None:
    expected = h(b"trishool-weights-v1\x00" + "módel/ß.bin".encode() + b"\x00" + bytes.fromhex(A))

    assert merkle_root([("módel/ß.bin", A)]) == expected.hex()


def test_changing_one_file_hash_changes_the_root() -> None:
    assert merkle_root([("a", A), ("b", B)]) != merkle_root([("a", A), ("b", C)])


def test_zero_files_is_invalid() -> None:
    with pytest.raises(WeightsError) as err:
        merkle_root([])

    assert err.value.code == "bad_weights"


def spec(**over: Any) -> WeightsSpec:
    manifest = over.pop("manifest", [{"path": "a", "size": 1, "sha256": A}])
    root = over.pop("merkle_root", None) or merkle_root(
        [(m["path"], m["sha256"]) for m in manifest] or [("x", A)]
    )
    body = {
        "source": "hf_public",
        "repo": REPO,
        "commit": COMMIT,
        "manifest": manifest,
        "merkle_root": root,
        **over,
    }
    return WeightsSpec.model_validate(body)


def test_a_well_formed_block_passes() -> None:
    validate_weights(spec())


def test_a_gated_block_names_its_account() -> None:
    validate_weights(spec(source="hf_gated", resource="trishool-hf"))


@pytest.mark.parametrize(
    "over",
    [
        {"source": "hf_gated"},
        {"source": "hf_public", "resource": "trishool-hf"},
        {"source": "hf_private", "resource": "trishool-hf"},
        {"source": "hf_gated", "resource": "../x"},
        {"source": "hf_gated", "resource": ""},
    ],
    ids=["gated-no-account", "public-with-account", "private-with-account", "bad-account", "empty"],
)
def test_resource_goes_only_with_a_gated_source(over: dict[str, Any]) -> None:
    with pytest.raises(WeightsError) as err:
        validate_weights(spec(**over))

    assert err.value.code == "bad_weights"


@pytest.mark.parametrize(
    "over",
    [
        {"source": "wenc"},
        {"repo": "no-slash"},
        {"repo": "a/b/c"},
        {"commit": "main"},
        {"commit": COMMIT.upper()},
        {"merkle_root": "00" * 32},
        {"manifest": []},
        {"manifest": [FB, FA]},
        {"manifest": [FA, FA]},
        {"manifest": [{"path": "../etc/passwd", "size": 1, "sha256": A}]},
        {"manifest": [{"path": "/abs", "size": 1, "sha256": A}]},
        {"manifest": [{"path": "a", "size": -1, "sha256": A}]},
        {"manifest": [{"path": "a", "size": 1, "sha256": "XYZ"}], "merkle_root": A},
    ],
    ids=[
        "source",
        "repo-no-org",
        "repo-nested",
        "commit-branch",
        "commit-upper",
        "root-mismatch",
        "empty",
        "unsorted",
        "duplicate",
        "dotdot",
        "absolute",
        "negative-size",
        "bad-hash",
    ],
)
def test_a_malformed_block_is_refused(over: dict[str, Any]) -> None:
    with pytest.raises(WeightsError) as err:
        validate_weights(spec(**over))

    assert err.value.code == "bad_weights"


def _vectors() -> dict[str, Any]:
    return json.loads(VECTORS.read_text()) if VECTORS.exists() else {"cases": [], "invalid": []}


def _spec(manifest: list[dict[str, Any]], root: str) -> WeightsSpec:
    return WeightsSpec.model_validate(
        {
            "source": "hf_public",
            "repo": REPO,
            "commit": COMMIT,
            "merkle_root": root,
            "manifest": manifest,
        }
    )


@pytest.mark.parametrize("case", _vectors()["cases"], ids=lambda c: c["name"])
def test_platform_vectors_give_the_same_leaves_and_root(case: dict[str, Any]) -> None:
    pairs = [(f["path"], f["sha256"]) for f in case["manifest"]]

    assert [leaf_hash(p, d).hex() for p, d in pairs] == case["leaves"]
    assert merkle_root(pairs) == case["merkle_root"]
    validate_weights(_spec(case["manifest"], case["merkle_root"]))


def test_platform_vector_leaf_prefix_and_exclusions_are_ours() -> None:
    assert bytes.fromhex(_vectors()["leaf_prefix_hex"]) == LEAF_PREFIX
    assert set(_vectors()["excluded_paths"]) == EXCLUDED_PATHS


def test_platform_tamper_vector_changes_the_root() -> None:
    tamper = _vectors()["tamper"]
    root = merkle_root([(f["path"], f["sha256"]) for f in tamper["manifest"]])
    changed = merkle_root([(f["path"], f["sha256"]) for f in tamper["tampered_manifest"]])

    assert (root, changed) == (tamper["merkle_root"], tamper["tampered_merkle_root"])
    with pytest.raises(WeightsError):
        validate_weights(_spec(tamper["tampered_manifest"], tamper["merkle_root"]))


@pytest.mark.parametrize("case", _vectors()["invalid"], ids=lambda c: c["name"])
def test_platform_invalid_manifests_are_refused(case: dict[str, Any]) -> None:
    # The root is the manifest's own, so only the manifest's fault can refuse it.
    with pytest.raises((WeightsError, ValueError)):
        root = merkle_root([(f["path"], f["sha256"]) for f in case["manifest"]])
        validate_weights(_spec(case["manifest"], root))
