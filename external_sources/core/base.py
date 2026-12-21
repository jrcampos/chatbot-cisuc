"""
Plugin contract shared by every external source: `SourcePlugin` returns the records of its
domain (for projects: `projects.common.record.NormalizedRecord`) and reports what it could not
read (`Failure`) and why a result is incomplete (`FetchOutcome.partial_reasons`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Failure:
    """
    One item that could not be processed. Nothing is dropped silently: the store keeps
    every failure (dead-letter table) with its raw payload so it can be retried or re-read.

    `stage`: fetch | normalize | detail | document | enrich | load | embed.
    `key`: what failed (a natural key, `scope:page3`, a URL).
    """

    stage: str
    key: str
    error: str
    payload: Any = None
    retryable: bool = True

    @classmethod
    def from_exception(cls, stage: str, key: str, exc: BaseException, payload: Any = None) -> Failure:
        from external_sources.core.resilience import redact
        return cls(stage, key, f"{type(exc).__name__}: {redact(str(exc))[:1000]}", payload)


@dataclass
class FetchOutcome:
    """
    What a plugin run produced: the records it could build, every failure, why the result is
    incomplete (`partial_reasons`) and how many items it left out on purpose, by reason (`skipped`).
    `complete` is False when part of the source could not be read (a page, a query, the whole API)
    or a content rule rejected everything it judged: absent records must then not be
    treated as evidence that a record disappeared.
    """

    records: list[Any]
    failures: list[Failure] = field(default_factory=list)
    partial_reasons: list[str] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return not self.partial_reasons


def _never() -> bool:
    return False


# A scope rule that rejects every one of at least this many items is reported as possibly outdated.
RULE_SAMPLE = 5


class SourcePlugin(ABC):
    """
    Abstract contract every extraction plugin must implement.

    A plugin is responsible for one source. `fetch()` is the only required
    behaviour: go get the data, normalize it, return it. Plugins do not
    write to any storage themselves — that's the caller's job (for projects,
    `projects/common/store/runner.py`). A plugin with a declarative field spec exposes it
    as `field_spec`.

    Resilient plugins also fill `self.failures` (items that could not be read or
    normalized) and `self.partial_reasons` during `fetch()` instead of raising, and
    check `self.stop_requested()` between units of work (SIGTERM: finish the current
    item). `collect()` wraps any plugin, resilient or not, into a `FetchOutcome`.

    Nothing is left out silently: an item dropped on a field (closed, duplicate) goes through
    `skip(reason)`, an item judged by a rule on its content (scope, audience, ...) through
    `keep(rule, ok)`. A content rule that rejects every item it judged (at least RULE_SAMPLE) makes
    the run partial, so an outdated rule never expires the records it stopped seeing.
    """

    name: str
    field_spec: Any = None
    stop_requested: Callable[[], bool] = staticmethod(_never)

    def skip(self, reason: str, count: int = 1) -> None:
        """Count `count` items left out on purpose; the counts are reported with the run."""
        if count:
            skipped = self.__dict__.setdefault("skipped", {})
            skipped[reason] = skipped.get(reason, 0) + count

    def keep(self, rule: str, ok: bool) -> bool:
        """`ok`, the verdict of the content rule `rule` on one item, counted per rule."""
        kept, dropped = self.__dict__.setdefault("rules", {}).get(rule, (0, 0))
        self.rules[rule] = (kept + ok, dropped + (not ok))
        if not ok:
            self.skip(rule)
        return ok

    def _outdated_rules(self) -> list[str]:
        return [f"rule {rule!r} rejected all {dropped} items it judged (outdated rule or changed source?)"
                for rule, (kept, dropped) in self.__dict__.get("rules", {}).items()
                if not kept and dropped >= RULE_SAMPLE]

    @abstractmethod
    def fetch(self) -> list[Any]:
        """Fetch and normalize records from this plugin's source."""
        raise NotImplementedError

    def collect(self) -> FetchOutcome:
        """Run `fetch()` and report records, failures and partial reasons; never raises."""
        self.failures: list[Failure] = []
        self.partial_reasons: list[str] = []
        self.skipped: dict[str, int] = {}
        self.rules: dict[str, tuple[int, int]] = {}
        try:
            records = self.fetch()
        except Exception as exc:  # noqa: BLE001 — the source failed as a whole; report it
            failure = Failure.from_exception("fetch", self.name, exc)
            return FetchOutcome([], [*self.failures, failure],
                                [*self.partial_reasons, f"fetch failed: {failure.error[:200]}"], dict(self.skipped))
        return FetchOutcome(list(records), list(self.failures), [*self.partial_reasons, *self._outdated_rules()],
                            dict(self.skipped))


