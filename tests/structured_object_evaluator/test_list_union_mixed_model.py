"""A ``List[Union[str, Model]]`` compares element by element (#685).

The list path used to be chosen from the first present element: a model
first sent the whole list to the structured comparator, which called
``compare_with`` on the string elements and raised ``AttributeError``; a
string first sent it to the primitive comparator, which scored models by
their string form. Order must not decide the path, and each pair is scored
by its own types: model against model recursively, scalar against scalar
with the field comparator, and a model against a scalar as a mismatch.
"""

from typing import List, Union

import pytest

from stickler import ComparableField, StructuredModel


class Item(StructuredModel):
    name: str = ComparableField()


class Doc(StructuredModel):
    rows: List[Union[str, Item]] = ComparableField()


def _outcome(gt, pred):
    result = Doc(rows=gt).compare_with(
        Doc(rows=pred),
        include_confusion_matrix=True,
        document_non_matches=True,
        document_field_comparisons=True,
    )
    counts = result["confusion_matrix"]["fields"]["rows"]["overall"]
    return {
        "score": pytest.approx(result["overall_score"]),
        "compare": pytest.approx(Doc(rows=gt).compare(Doc(rows=pred))),
        "counts": {k: counts[k] for k in ("tp", "fa", "fd", "fn", "tn")},
        "non_matches": [
            (entry["field_path"], str(entry["non_match_type"]).split(".")[-1])
            for entry in result["non_matches"]
        ],
    }


_NONE = {"tp": 0, "fa": 0, "fd": 0, "fn": 0, "tn": 0}
A, B = Item(name="a"), Item(name="b")


@pytest.mark.parametrize(
    "gt, pred, counts, score",
    [
        # Identical mixed lists, either order, and reordered.
        ([A, "x"], [A, "x"], {"tp": 2}, 1.0),
        (["x", A], ["x", A], {"tp": 2}, 1.0),
        ([A, "x"], ["x", A], {"tp": 2}, 1.0),
        # One element wrong, of either type, in either position.
        ([A, "x"], [A, "z"], {"tp": 1, "fd": 1}, 0.5),
        (["x", A], ["z", A], {"tp": 1, "fd": 1}, 0.5),
        ([A, "x"], [B, "x"], {"tp": 1, "fd": 1}, 0.5),
        (["x", A], ["x", B], {"tp": 1, "fd": 1}, 0.5),
        # Homogeneous lists keep their existing semantics.
        ([A, B], [A, B], {"tp": 2}, 1.0),
        (["x", "y"], ["x", "y"], {"tp": 2}, 1.0),
        # A model against a scalar is a mismatch, not a string comparison.
        ([A, "x"], ["x", "y"], {"tp": 1, "fd": 1}, 0.5),
        (["x", A], [A, B], {"tp": 1, "fd": 1}, 0.5),
        # Unmatched elements of either type.
        ([A, "x"], [A], {"tp": 1, "fn": 1}, 0.5),
        ([A], [A, "x"], {"tp": 1, "fa": 1}, 0.5),
    ],
)
def test_mixed_list_elements_compare_by_their_own_types(gt, pred, counts, score):
    outcome = _outcome(gt, pred)
    assert outcome["counts"] == {**_NONE, **counts}
    assert outcome["score"] == score
    assert outcome["compare"] == score


def test_mixed_list_reports_name_the_wrong_element():
    outcome = _outcome([A, "x"], [A, "z"])
    assert outcome["non_matches"] == [("rows[1]", "FALSE_DISCOVERY")]

    outcome = _outcome(["x", A], ["x", B])
    assert outcome["non_matches"] == [("rows[1]", "FALSE_DISCOVERY")]


def test_mixed_list_evaluator_format():
    result = Doc(rows=[A, "x"]).compare_with(Doc(rows=[A, "x"]), evaluator_format=True)
    assert isinstance(result, dict)
    assert result["overall"]["f1"] == pytest.approx(1.0)
