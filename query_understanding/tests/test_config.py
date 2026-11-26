from pathlib import Path

import pytest
import yaml

from query_understanding.config import CONFIG_DIR, ConfigError, load_config
from query_understanding.routing import route_sources


def test_schema_enums_match_config():
    cfg = load_config()
    props = cfg["_schema"]["properties"]
    assert set(props["intent"]["enum"]) == set(cfg["intents"])
    assert set(props["topics"]["items"]["enum"]) == set(cfg["topics"])
    assert set(props["sub_queries"]["items"]["properties"]["source"]["enum"]) == set(cfg["sources"])


def test_bad_config_fails_loudly(tmp_path: Path):
    data = yaml.safe_load((CONFIG_DIR / "intents.yaml").read_text())
    data["topics"]["people"]["sources"] = ["no.such.source"]
    p = tmp_path / "intents.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError):
        load_config(p)


def test_routing_examples():
    cfg = load_config()
    assert route_sources("forbidden", ["people"], cfg) == []
    assert route_sources("fact_lookup", [], cfg) == ["cisuc.all"]
    assert route_sources("fact_lookup", ["publications"], cfg) == ["cisuc.publications"]
    assert route_sources("web_fetch", ["calls"], cfg) == ["external.calls"]
    assert route_sources("web_fetch", ["calls"], cfg, available_only=True) == []
    assert "cisuc.static" in route_sources("navigation", ["people"], cfg)
