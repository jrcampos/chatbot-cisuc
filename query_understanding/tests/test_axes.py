from query_understanding.axes import AXES, to_axes, to_intent


def test_axes_round_trip_is_lossless():
    for intent in AXES:
        assert to_intent(to_axes(intent)) == intent


def test_safety_axis_dominates():
    assert to_intent({"task": "lookup", "scope": "cisuc", "safety": "blocked", "dialogue": "complete"}) == "forbidden"
