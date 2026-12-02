import shutil
from pathlib import Path

import pytest
import yaml

from query_understanding.config import CONFIG_DIR, ConfigError, load_config
from query_understanding.contract import schema


def _copy(tmp_path: Path) -> Path:
    for name in ("intents.yaml", "entities.yaml", "extraction.yaml"):
        shutil.copy(CONFIG_DIR / name, tmp_path / name)
    return tmp_path


def _edit(path: Path, change) -> None:
    data = yaml.safe_load(path.read_text())
    change(data)
    path.write_text(yaml.safe_dump(data, allow_unicode=True))


def test_schema_enums_follow_the_config():
    cfg = load_config()
    props = schema(cfg)["properties"]
    assert set(props["domain"]["enum"]) >= set(cfg["topics"])
    assert set(props["entities"]["items"]["properties"]["type"]["enum"]) >= {"person", "project", "group"}


def test_version_changes_with_the_files(tmp_path: Path):
    d = _copy(tmp_path)
    before = load_config(d)["_version"]
    _edit(d / "intents.yaml", lambda c: c["limits"].update(max_topics=3))
    assert load_config(d)["_version"] != before


@pytest.mark.parametrize("change", [
    lambda c: c["cues"]["intents"].update(no_such_intent=["x"]),
    lambda c: c["cues"]["intents"]["forbidden"].append("(unclosed"),
    lambda c: c["clarify_templates"]["generic"].pop("pt"),
    lambda c: c.update(default_intent="no_such_intent"),
    lambda c: c.pop("limits"),
])
def test_bad_intents_config_fails_loudly(tmp_path: Path, change):
    d = _copy(tmp_path)
    _edit(d / "intents.yaml", change)
    with pytest.raises(ConfigError):
        load_config(d)


def test_unknown_population_topic_fails_loudly(tmp_path: Path):
    d = _copy(tmp_path)
    _edit(d / "entities.yaml", lambda c: next(iter(c["populations"].values())).update(topic="nowhere"))
    with pytest.raises(ConfigError):
        load_config(d)
