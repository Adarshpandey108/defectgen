from pathlib import Path

import pytest

from defectgen.config import ConfigError, find_config_dir, get, load_config


def test_load_by_name_from_repo_configs():
    cfg = load_config("data")
    assert cfg["category"] == "leather"
    assert cfg["defect_types"] == ["color", "cut", "fold", "glue", "poke"]


@pytest.mark.parametrize("name", ["data", "detector", "lora", "generate"])
def test_all_repo_configs_load(name):
    assert isinstance(load_config(name), dict)


def test_load_by_explicit_path(tmp_path: Path):
    path = tmp_path / "x.yaml"
    path.write_text("a:\n  b: 3\n")
    assert load_config(path) == {"a": {"b": 3}}


def test_empty_file_returns_empty_dict(tmp_path: Path):
    (tmp_path / "empty.yaml").write_text("")
    assert load_config("empty", config_dir=tmp_path) == {}


def test_missing_file_raises(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_config("nope", config_dir=tmp_path)


def test_non_mapping_raises(tmp_path: Path):
    (tmp_path / "list.yaml").write_text("- 1\n- 2\n")
    with pytest.raises(ConfigError):
        load_config("list", config_dir=tmp_path)


def test_env_override(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DEFECTGEN_CONFIG_DIR", str(tmp_path))
    assert find_config_dir() == tmp_path


def test_get_dotted_key():
    cfg = {"a": {"b": {"c": 1}}}
    assert get(cfg, "a.b.c") == 1
    assert get(cfg, "a.x", default=None) is None
    with pytest.raises(ConfigError):
        get(cfg, "a.x")
