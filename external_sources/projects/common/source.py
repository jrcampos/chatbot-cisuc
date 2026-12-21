"""
Base of the project sources whose payloads are mapped by one declarative field spec: GET through
the shared cached client, one payload per call, failures isolated per page and per call, and
only open / forthcoming calls kept. A subclass yields `(payload, programme)` pairs in `payloads()`.
"""

from __future__ import annotations

import json
import re
import unicodedata
from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, date, datetime
from typing import Any

from external_sources.core.base import Failure, SourcePlugin
from external_sources.projects.common.normalization import apply_spec, dedupe_by_natural_key, load_spec
from external_sources.projects.common.record import NormalizedRecord
from external_sources.projects.common.registry import package_config


def fold(text: str) -> str:
    """`text` without accents."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(text or "").lower())


def same_title(a: str, b: str) -> bool:
    """Most words of the shorter title appear in the other: a plan or calendar and the call it announces
    word one title differently ("I&DT centrado na ..." / "Investigação e Desenvolvimento Tecnológico ...")."""
    words_a, words_b = set(words(a)), set(words(b))
    shorter = min(len(words_a), len(words_b))
    return shorter > 0 and len(words_a & words_b) / shorter >= 0.8


class SpecSource(SourcePlugin):
    """A source of calls in one country and language, configured by its package's source.yaml and
    mapped by its `fields` spec."""

    country_scope: str
    language: str
    statuses = ("open", "forthcoming")

    def __init__(self, fetcher: Any, http: Any = None, now: datetime | None = None, **_: Any) -> None:
        self.package = type(self).__module__.split(".")[2]
        self.config = package_config(self.package)
        self.field_spec = self.spec("fields")
        self.fetcher = fetcher
        self.http = http
        self._now = now
        self.failures: list[Failure] = []
        self.partial_reasons: list[str] = []

    def spec(self, name: str) -> Any:
        """The field spec `name` of the source.yaml's `specs`."""
        return load_spec(self.config["specs"][name], f"{self.package}/source.yaml specs.{name}")

    @property
    def today(self) -> date:
        """The run's date (`now`, else the current UTC date)."""
        return (self._now or datetime.now(UTC)).date()

    @abstractmethod
    def payloads(self) -> Iterator[tuple[dict[str, Any], str | None]]:
        """Every call of the source as (raw payload, programme label)."""

    def fetch(self) -> list[NormalizedRecord]:
        records: list[NormalizedRecord] = []
        for raw, programme in self.payloads():
            if self.stop_requested():
                self.partial_reasons.append(f"interrupted after {len(records)} calls")
                break
            try:
                record = self.record(raw, programme)
                if not record.natural_key:
                    raise ValueError("empty natural_key after normalization")
                records.append(record)
            except Exception as exc:  # noqa: BLE001 — one bad call never stops the source
                self.fail("normalize", str(raw.get("url") or "?"), exc, raw)
        records, duplicates = dedupe_by_natural_key(records)
        self.skip("duplicate", duplicates)
        return [r for r in records if r.status in self.statuses or self.skip(f"status:{r.status}")]

    def spec_for(self, raw: dict[str, Any]) -> Any:
        """The field spec that maps `raw` (a source with several payload shapes overrides this)."""
        return self.field_spec

    def record(self, raw: dict[str, Any], programme: str | None = None) -> NormalizedRecord:
        """One raw payload mapped by its spec; unmapped raw keys become a schema_drift gap."""
        spec = self.spec_for(raw)
        applied = apply_spec(spec, raw, {"record_type": "call", "now": self._now or datetime.now(UTC)})
        unknown = sorted(set(raw) - spec.declared_keys())
        targets = [*applied["fields"], *(f"details.{k}" for k in applied["details"])]
        return NormalizedRecord(
            **{"natural_key": "", "title": "", "source_url": "", **applied["fields"]},
            record_type="call", domain="projects", programme=programme, country_scope=self.country_scope,
            details={"language": self.language, **applied["details"]}, raw=raw,
            field_sources=dict.fromkeys(targets, "api"),
            data_gaps=[{"field": "raw", "kind": "schema_drift", "reason": "unmapped raw keys", "keys": unknown}]
            if unknown else [],
        )

    def isolated(self, key: str, produce: Callable[..., Iterable[tuple[dict[str, Any], str | None]]],
                 *args: Any) -> Iterator[tuple[dict[str, Any], str | None]]:
        """The payloads `produce(*args)` yields for one page or item; an error there is recorded against
        `key` and the source goes on with the next one."""
        try:
            yield from produce(*args)
        except Exception as exc:  # noqa: BLE001 — one page that cannot be read never stops the source
            self.fail("parse", key, exc)

    def get(self, url: str) -> bytes | None:
        """The body at `url`, or None; a failed request is recorded (the run is then partial) even when the
        fetcher still returns its stored copy, which is used: a failed refresh never passes as fresh data."""
        result = self.fetcher.get(url)
        if result.body is not None and result.status != "error":
            return result.body
        stored = "; the stored copy is used" if result.body is not None else ""
        self.fail("fetch", url, f"{result.status}: {result.error or 'no body'}{stored}")
        return result.body

    def expect(self, found: list[Any], url: str, what: str) -> list[Any]:
        """`found`, with a failure recorded when it is empty: the page at `url` should always have `what`,
        so none means its layout changed, not that there are no calls."""
        if not found:
            self.fail("parse", url, f"no {what} found (page layout changed?)")
        return found

    def get_json(self, url: str) -> Any:
        body = self.get(url)
        return None if body is None else json.loads(body)

    def fail(self, stage: str, key: str, exc: BaseException | str, payload: Any = None) -> None:
        """Record a failure; any failure makes the run partial, so a call it hides is not counted absent."""
        failure = (Failure.from_exception(stage, key, exc, payload) if isinstance(exc, BaseException)
                   else Failure(stage, key, exc, payload))
        self.failures.append(failure)
        self.partial_reasons.append(f"{stage} failed for {key}: {failure.error[:200]}")
