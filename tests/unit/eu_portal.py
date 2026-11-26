"""The EU Funding & Tenders plugin's config, for tests that run the shared code with real rules."""

from external_sources.projects.common.verification import Verifier, load_verification_policy
from external_sources.projects.eu_funding_tenders import CONFIG_DIR, source_page, topic_page_url

PROGRAMMES = CONFIG_DIR / "programmes.yaml"
PROFILES = CONFIG_DIR / "programme_profiles.yaml"
DOCUMENT_POLICY = CONFIG_DIR / "document_policy.yaml"
DOCUMENT_FIELDS = CONFIG_DIR / "document_fields.yaml"
QUALITY_POLICY = CONFIG_DIR / "quality_policy.yaml"
VERIFICATION_POLICY = CONFIG_DIR / "verification_policy.yaml"
VERDICTS = CONFIG_DIR / "verification_verdicts.yaml"

__all__ = ["CONFIG_DIR", "source_page", "topic_page_url", "verifier"]


def verifier(policy=None, **kwargs) -> Verifier:
    """A Verifier with the portal's programme catalogue and topic pages."""
    return Verifier(policy or load_verification_policy(VERIFICATION_POLICY), programmes_path=PROGRAMMES,
                    source_page=source_page, **kwargs)
