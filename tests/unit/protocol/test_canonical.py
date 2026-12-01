import math
from typing import Any

import pytest

from trishool_miner.protocol.canonical import canonicalize


def test_rfc8785_sorting_example() -> None:
    obj = {
        "\u20ac": "Euro Sign",
        "\r": "Carriage Return",
        "\ufb33": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\U0001f600": "Emoji: Grinning Face",
        "\u0080": "Control",
        "\u00f6": "Latin Small Letter O With Diaeresis",
    }
    out = canonicalize(obj).decode("utf-8")
    keys_in_order = ["\r", "1", "\u0080", "\u00f6", "\u20ac", "\U0001f600", "\ufb33"]
    positions = [out.index(f'"{k}"'.replace("\r", "\\r")) for k in keys_in_order]
    assert positions == sorted(positions)
    assert out.startswith('{"\\r":"Carriage Return","1":"One","\u0080":"Control"')


def test_rfc8785_structure_example() -> None:
    obj = {
        "numbers": [333333333.33333329, 1e30, 4.5, 2e-3, 1e-27],
        "string": '\u20ac$\x0f\nA\'B"\\\\"/',
        "literals": [None, True, False],
    }
    expected = (
        '{"literals":[null,true,false],'
        '"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],'
        '"string":"\u20ac$\\u000f\\nA\'B\\"\\\\\\\\\\"/"}'
    )
    assert canonicalize(obj) == expected.encode("utf-8")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "0"),
        (-0.0, "0"),
        (1.0, "1"),
        (-1.0, "-1"),
        (0.1, "0.1"),
        (1e21, "1e+21"),
        (1e20, "100000000000000000000"),
        (1.5e-7, "1.5e-7"),
        (1e-6, "0.000001"),
        (123.456, "123.456"),
        (5e-324, "5e-324"),
        (1.7976931348623157e308, "1.7976931348623157e+308"),
        (2**63, "9223372036854775808"),
        (-42, "-42"),
    ],
)
def test_numbers(value: float, expected: str) -> None:
    assert canonicalize(value) == expected.encode()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValueError):
        canonicalize(bad)


def test_rejects_non_str_keys_and_unknown_types() -> None:
    bad_obj: Any = {1: "a"}
    with pytest.raises(TypeError):
        canonicalize(bad_obj)
    with pytest.raises(TypeError):
        canonicalize(b"bytes")


def test_control_char_escapes() -> None:
    assert canonicalize("\x00\x1f\x08\x0c\x7f") == b'"\\u0000\\u001f\\b\\f\x7f"'


def test_no_whitespace_and_nesting() -> None:
    assert (
        canonicalize({"b": [1, {"d": 1, "c": 2}], "a": None}) == b'{"a":null,"b":[1,{"c":2,"d":1}]}'
    )


def test_bool_is_not_int() -> None:
    assert canonicalize([True, 1]) == b"[true,1]"
