"""Opt-in behaviour changes of the query-understanding path.

Each switch is an environment variable read WHEN IT IS USED and is off unless it is exactly ``true``
(case-insensitive), so a deployment that sets none behaves exactly as before. They are independent:
each one can be evaluated alone.

QU_RETRIEVE_ON_DIRECT        clarification / off-topic plans that came from the model (not from the
                             rule gate) are searched like any question; a clarification that needs
                             context the user did not give (a pronoun, an ambiguous name) is still asked
QU_REQUIRE_CUE               a model-only off_topic or clarification needs a deterministic cue to stand
QU_ENTITY_PRECEDENCE         a linked entity of the asked-for type is looked up, not turned into a set
                             over every entity of that type
QU_FACTS_ENTITY_MODE         no "Structured profile" block when every clause is an entity lookup
QU_BREAKER_TRANSPORT_ONLY    only transport errors (timeout, connection, HTTP) open the circuit breaker,
                             and after the cool-down one probe request decides if it closes
QU_SCHEMA_RELAX              a model output with a descriptor without criteria (it becomes an
                             unknown_name) or a clause pointing at a missing entity (the index is
                             dropped) keeps the rest of the plan instead of failing as a whole
QU_FACTS_SKIP_EMPTY          a set with no rows produces no facts block (the answer rests on the passages)
QU_INTERSECT                 asked for people with a group and a project linked, the people in both are listed,
                             instead of their union or a text filter
"""
from __future__ import annotations

import os

SWITCHES = (
    "QU_RETRIEVE_ON_DIRECT",
    "QU_REQUIRE_CUE",
    "QU_ENTITY_PRECEDENCE",
    "QU_FACTS_ENTITY_MODE",
    "QU_BREAKER_TRANSPORT_ONLY",
    "QU_SCHEMA_RELAX",
    "QU_FACTS_SKIP_EMPTY",
    "QU_INTERSECT",
)


def enabled(name: str) -> bool:
    return os.environ.get(name, "false").strip().lower() == "true"
