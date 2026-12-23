"""Binding 2's wire shapes: `declared.binding` and `evidence.engine` appear only on a box that
binds its engine, so a binding-1 box sends exactly the bytes it sent before."""

import json

import pytest
from pydantic import ValidationError

from trishool_miner.protocol import objects

from .test_vectors import VALID

ENGINE = {"release_id": "c15a", "digest": "sha256:" + "2" * 64}


def evidence() -> dict:
    return json.loads(VALID["evidence_bound"]["frame"])["body"]["evidence"]


def test_a_binding_1_evidence_has_no_engine_field() -> None:
    dumped = objects.EvidenceObject.model_validate(evidence()).model_dump(mode="json")

    assert "engine" not in dumped


def test_a_binding_2_evidence_names_its_engine() -> None:
    dumped = objects.EvidenceObject.model_validate({**evidence(), "engine": ENGINE}).model_dump(
        mode="json"
    )

    assert dumped["engine"] == ENGINE


@pytest.mark.parametrize(
    "bad",
    [
        {"release_id": "c15a"},
        {**ENGINE, "extra": "x"},
        {**ENGINE, "digest": "sha256:" + "Z" * 64},
        {**ENGINE, "release_id": ""},
    ],
)
def test_an_engine_object_is_strict(bad: dict) -> None:
    with pytest.raises(ValidationError):
        objects.EvidenceObject.model_validate({**evidence(), "engine": bad})


def test_declared_binding_is_left_out_unless_the_box_binds_its_engine() -> None:
    declared = objects.Declared.model_validate(
        json.loads(VALID["hello_with_e2e"]["frame"])["body"]["declared"]
    )

    assert "binding" not in declared.model_dump(mode="json")
    assert declared.model_copy(update={"binding": 2}).model_dump(mode="json")["binding"] == 2
