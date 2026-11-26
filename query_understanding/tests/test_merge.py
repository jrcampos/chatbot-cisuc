from query_understanding.retrieval import concat_truncate, merge_ranked


def test_current_production_merge_drops_second_entity():
    a = [f"A{i}" for i in range(15)]
    b = [f"B{i}" for i in range(15)]
    assert not any(x.startswith("B") for x in concat_truncate([a, b], 15))   # the bug, reproduced


def test_every_requested_entity_survives():
    lists = [[f"{e}{i}" for i in range(15)] for e in "ABCD"]
    out = merge_ranked(lists, 15)
    for e in "ABCD":
        assert sum(x.startswith(e) for x in out) >= 15 // 4
    assert len(out) == 15


def test_dedup_is_stable_and_shared_items_rank_higher():
    a = ["x", "A1", "A2", "A3"]
    b = ["B1", "x", "B2", "B3"]
    out = merge_ranked([a, b], 6)
    assert out.count("x") == 1 and out[0] == "x"
    assert merge_ranked([a, b], 6) == out == merge_ranked([list(a), list(b)], 6)


def test_single_list_and_empties():
    a = ["a", "b", "c"]
    assert merge_ranked([a], 2) == ["a", "b"]
    assert merge_ranked([[], a, []], 5) == a
    assert merge_ranked([], 5) == [] and merge_ranked([a], 0) == []
