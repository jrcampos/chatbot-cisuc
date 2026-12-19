"""The EU Funding & Tenders plugin's source.yaml sections, for tests that run the shared code with real rules."""

from external_sources.projects.common.registry import package_config, sources
from external_sources.projects.common.verification import Verifier, load_verification_policy
from external_sources.projects.eu_funding_tenders.client import source_page, topic_page_url

SOURCE_YAML = package_config("eu_funding_tenders")
_INFO = sources()["ft_portal"]
PROGRAMMES = _INFO.section("programmes")
PROFILES = _INFO.section("programme_profiles")
DOCUMENT_POLICY = _INFO.section("document_policy")
DOCUMENT_FIELDS = _INFO.section("document_fields")
QUALITY_POLICY = _INFO.section("quality_policy")
VERIFICATION_POLICY = _INFO.section("verification_policy")
VERDICTS = _INFO.section("verification_verdicts")

__all__ = ["source_page", "topic_page_url", "verifier"]


def verifier(policy=None, **kwargs) -> Verifier:
    """A Verifier with the portal's programme catalogue and topic pages."""
    return Verifier(policy or load_verification_policy(VERIFICATION_POLICY), programmes=PROGRAMMES,
                    source_page=source_page, **kwargs)
