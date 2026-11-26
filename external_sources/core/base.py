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
    What a plugin run produced: the records it could build, every failure, and why the
    result is incomplete (`partial_reasons`). `complete` is False when part of the source
    could not be read (a page, a query, the whole API): absent records must then not be
    treated as evidence that a record disappeared.
    """

    records: list[Any]
    failures: list[Failure] = field(default_factory=list)
    partial_reasons: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.partial_reasons


def _never() -> bool:
    return False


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
    """

    name: str
    field_spec: Any = None
    stop_requested: Callable[[], bool] = staticmethod(_never)

    @abstractmethod
    def fetch(self) -> list[Any]:
        """Fetch and normalize records from this plugin's source."""
        raise NotImplementedError

    def collect(self) -> FetchOutcome:
        """Run `fetch()` and report records, failures and partial reasons; never raises."""
        self.failures: list[Failure] = []
        self.partial_reasons: list[str] = []
        try:
            records = self.fetch()
        except Exception as exc:  # noqa: BLE001 — the source failed as a whole; report it
            failure = Failure.from_exception("fetch", self.name, exc)
            return FetchOutcome([], [*self.failures, failure],
                                [*self.partial_reasons, f"fetch failed: {failure.error[:200]}"])
        return FetchOutcome(list(records), list(self.failures), list(self.partial_reasons))


