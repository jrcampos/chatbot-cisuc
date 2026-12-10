"""Layout rules of external_sources: sources are discovered from their packages, each project source
package is self-contained, and the shared code names no source."""

import ast
from pathlib import Path

from external_sources.projects.common.registry import package_config as sources_config
from external_sources.projects.common.registry import sources

ROOT = Path(__file__).parents[2] / "external_sources"
PROJECTS = ROOT / "projects"
SOURCE_PACKAGES = [p.parent for p in PROJECTS.glob("*/source.yaml")]


def _imports(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return modules


POLICIES = ("programmes", "programme_profiles", "document_fields", "document_policy", "verification_policy",
            "verification_verdicts", "quality_policy")


def test_sources_are_discovered_with_their_config():
    found = sources()
    assert list(found) == ["eea_grants", "era_learn", "ft_portal", "ft_cascade", "ft_europeaid", "fct", "portugal2030", "pt_funders"]
    for info in found.values():  # the source's own section over the shared default
        for name in POLICIES:
            assert isinstance(info.section(name), dict)
        assert callable(info.build)
    assert sources()["eea_grants"].section("programmes") == {"programmes": {}}


def test_every_source_package_is_one_source_yaml_and_code():
    """No per-source config folder or __init__.py: a source is its source.yaml plus its modules."""
    for package in SOURCE_PACKAGES:
        assert not (package / "config").exists() and not (package / "__init__.py").exists(), package
        for name in ("sources", "specs"):
            assert name in sources_config(package.name), f"{package.name}/source.yaml lacks {name!r}"


def test_every_shipped_spec_and_policy_loads():
    from external_sources.projects.common.documents.policy import load_policy
    from external_sources.projects.common.documents.profiles import load_profiles
    from external_sources.projects.common.extraction.fields import load_families
    from external_sources.projects.common.normalization import load_spec
    from external_sources.projects.common.quality import load_quality_policy
    from external_sources.projects.common.verification import load_verdicts, load_verification_policy

    for name, info in sources().items():
        for spec in info.config["specs"].values():
            load_spec(spec, name)
        load_profiles(info.section("programme_profiles"), info.section("programmes"))
        load_policy(info.section("document_policy"))
        load_families(info.section("document_fields"))
        load_quality_policy(name, info.section("quality_policy"))
        load_verification_policy(info.section("verification_policy"))
        load_verdicts(info.section("verification_verdicts"))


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
