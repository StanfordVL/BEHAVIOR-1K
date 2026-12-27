from itertools import product

import pytest

from bddl.activity import (
    Conditions,
    evaluate_goal_conditions,
    get_goal_conditions,
    get_ground_goal_state_options,
    get_object_scope,
    get_reward,
)
from bddl.condition_evaluation import compile_state, create_scope, evaluate_state, get_ground_state_options
from bddl.predicates import Cooked, Filled, Frozen, Inside


def test_getting_a_drink_requires_exactly_two_ice_cubes():
    conditions = Conditions("getting_a_drink", 0, "behavior-1k")
    scope = get_object_scope(conditions)
    goal = get_goal_conditions(conditions, scope)
    options = get_ground_goal_state_options(conditions, scope, goal)
    cubes = conditions.parsed_objects["ice_cube.n.01"]
    assert len(options) == 6

    def holds(predicate, item, container):
        if predicate is Filled:
            return True
        return predicate is Inside and (item == "straw.n.04_1" or item in cubes[:count])

    for count in range(len(cubes) + 1):
        success = evaluate_goal_conditions(goal, holds)[0]
        assert success == (count == 2)
        assert any(evaluate_goal_conditions(option, holds)[0] for option in options) == success
        assert (get_reward(options, holds) == 1) == success


@pytest.mark.parametrize("n", [0, 1, 2, 3])
@pytest.mark.parametrize("operator", ["and", "or"])
def test_forn_compound_grounding(n, operator):
    objects = {"food": ["a", "b"]}
    scope = create_scope(objects)
    body = [operator, ["cooked", "?x"], ["not", ["frozen", "?x"]]]
    goal = compile_state([["forn", [str(n)], ["?x", "-", "food"], body]], scope, objects)
    options = get_ground_state_options(goal, scope, objects)

    facts = list(product((Cooked, Frozen), objects["food"]))

    def holds(predicate, item):
        return state[predicate, item]

    for values in product((False, True), repeat=len(facts)):
        state = dict(zip(facts, values))
        assert any(evaluate_state(option, holds)[0] for option in options) == evaluate_state(goal, holds)[0]


def test_excluding_a_conjunction_only_needs_one_false_clause():
    objects = {"food": ["a"], "other": ["b"]}
    scope = create_scope(objects)
    body = [
        "and",
        ["or", ["cooked", "?x"], ["frozen", "?x"]],
        ["or", ["cooked", "b"], ["frozen", "b"]],
    ]
    goal = compile_state([["forn", ["0"], ["?x", "-", "food"], body]], scope, objects)
    options = get_ground_state_options(goal, scope, objects)
    # Both predicates must be false for either a or b.
    assert [len(option) for option in options] == [2, 2]


@pytest.mark.parametrize("operator", ["not", "imply", "not_and"])
def test_negated_forn(operator):
    objects = {"food": ["a", "b", "c", "d"]}
    scope = create_scope(objects)
    exactly_one = ["forn", ["1"], ["?x", "-", "food"], ["cooked", "?x"]]
    if operator == "not_and":
        expression = ["not", ["and", exactly_one, ["frozen", "a"]]]
    elif operator == "imply":
        expression = ["imply", exactly_one, ["frozen", "a"]]
    else:
        expression = ["not", exactly_one]
    goal = compile_state([expression], scope, objects)
    options = get_ground_state_options(goal, scope, objects)
    # None cooked or any pair cooked, plus a frozen condition if present.
    assert len(options) == 7 + (operator != "not")

    def holds(predicate, item):
        return frozen if predicate is Frozen else cooked[item]

    for values in product((False, True), repeat=5):
        frozen = values[0]
        cooked = dict(zip(objects["food"], values[1:]))
        assert any(evaluate_state(option, holds)[0] for option in options) == evaluate_state(goal, holds)[0]
