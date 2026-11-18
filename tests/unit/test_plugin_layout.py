"""Layout rules of external_sources: sources are discovered from their packages, each project source
package is self-contained, and the shared code names no source."""

import ast
from pathlib import Path

from external_sources.projects.common.registry import sources

ROOT = Path(__file__).parents[2] / "external_sources"
PROJECTS = ROOT / "projects"
SOURCE_PACKAGES = [p for p in PROJECTS.iterdir() if p.is_dir() and (p / "__init__.py").exists() and p.name != "common"]


def _imports(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


def test_sources_are_discovered_with_their_config():
    found = sources()
    assert list(found) == ["ft_portal", "ft_cascade", "ft_europeaid"]
    for info in found.values():
        assert (info.config_dir / "quality_policy.yaml").exists()
        assert (info.config_dir / "programmes.yaml").exists()


def test_a_source_package_imports_no_other_source_package():
    for package in SOURCE_PACKAGES:
        others = {f"external_sources.projects.{p.name}" for p in SOURCE_PACKAGES if p != package}
        for path in package.rglob("*.py"):
            bad = {m for m in _imports(path) if any(m == o or m.startswith(o + ".") for o in others)}
            assert not bad, f"{path} imports another source: {bad}"


def test_shared_code_imports_no_source_package():
    shared = [*(ROOT / "core").rglob("*.py"), *(PROJECTS / "common").rglob("*.py")]
    sources_prefixes = [f"external_sources.projects.{p.name}" for p in SOURCE_PACKAGES]
    for path in shared:
        bad = {m for m in _imports(path) if any(m.startswith(p) for p in sources_prefixes)}
        assert not bad, f"{path} imports a source package: {bad}"


def test_core_does_not_depend_on_projects():
    for path in (ROOT / "core").rglob("*.py"):
        bad = {m for m in _imports(path) if m.startswith("external_sources.projects")}
        assert not bad, f"{path} imports projects code: {bad}"
