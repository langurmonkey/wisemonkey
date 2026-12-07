"""Tests for agent/config.py — singleton, dot-notation, load/save/reload."""

import unittest

from tests.conftest import BaseTest
from agent.config import Config, get_config


class TestConfigSingleton(BaseTest):
    def test_one_instance_and_reset_reloads_the_defaults(self):
        assert Config() is Config() is get_config()
        config = Config()
        config._config = {"changed": True}
        config.reset()
        assert {"agent", "model"} <= set(config.to_dict())
        # set()/has()/to_dict() operate on a copy of the nested dicts.
        snapshot = config.to_dict()
        snapshot["agent"]["max_turns"] = 999
        assert config.get("agent.max_turns") != 999


class TestGetSet(BaseTest):
    def test_dot_notation_get_set_and_has(self):
        config = Config()
        config.reset()
        assert config.get("agent.max_turns") == 50
        assert config.get("nonexistent.key") is None
        assert config.get("nonexistent.key", "fallback") == "fallback"

        config.set_no_save("agent.max_turns", 99)
        config.set_no_save("a.b.c.d", 42)  # creates the intermediate keys
        assert config.get("agent.max_turns") == 99
        assert config.get("a.b.c.d") == 42
        assert config.has("agent.max_turns") is True
        assert config.has("a.b.c.d.e") is False
        assert config.has("agent.nonexistent") is False


class TestLoadSave(BaseTest):
    def test_load_reload_and_save_round_trip(self):
        config = Config()
        cfg = self._default_config()
        cfg["agent"]["max_turns"] = 12
        path = self._write_config(cfg)
        config.load(path)
        assert config.config_path == path
        assert config.get("agent.max_turns") == 12

        cfg["agent"]["max_turns"] = 27
        self._write_config(cfg)
        config.reload()
        assert config.get("agent.max_turns") == 27

        config.set_no_save("agent.max_turns", 88)
        config.save()
        # A fresh instance reads the saved value back.
        del Config._instance
        reloaded = Config()
        reloaded.load(path)
        assert reloaded.get("agent.max_turns") == 88

    def test_a_missing_file_falls_back_to_the_repo_config(self):
        config = Config()
        config.load(self._tmpdir / "nonexistent.yaml")
        assert config.get("agent.max_turns") is not None


class TestModelSections(BaseTest):
    """Model config is per role: `model.main` for the agent, `model.sub` for sub-agents."""

    def test_the_shipped_defaults_are_nested(self):
        config = Config()
        config.reset()
        assert config.get("model.main.name")
        assert config.get("model.provider") is None  # no flat endpoint left

    def test_a_legacy_flat_block_is_moved_under_main(self):
        """Without migration an existing config silently loses its endpoint."""
        legacy = self._default_config()
        legacy["model"] = {"provider": "anthropic", "name": "claude",
                           "base_url": "https://api.anthropic.com",
                           "thinking": {"effort": "high"}, "extra": "kept"}
        config = Config()
        config.load(self._write_config(legacy))
        assert config.get("model.main.name") == "claude"
        assert config.get("model.main.provider") == "anthropic"
        assert config.get("model.main.thinking.effort") == "high"
        assert config.get("model.extra") == "kept"  # non-endpoint keys stay put

    def test_a_rooted_block_is_turned_into_a_section_in_one_write(self):
        from agent.config import migrate_model_section

        flat = {"model": {"name": "x", "sub": {"name": "y"}}}
        assert migrate_model_section(flat) is True
        assert flat["model"]["main"] == {"name": "x"}
        assert flat["model"]["sub"] == {"name": "y"}
        # Idempotent, and a config that never had a flat block is untouched.
        assert migrate_model_section(flat) is False
        assert migrate_model_section({"model": {"main": {"name": "z"}}}) is False
        assert migrate_model_section({}) is False


class _DictConfig:
    """A real dict with the Config accessors, for router section tests."""

    def __init__(self, data):
        self.data = data

    def get(self, key, default=None):
        node = self.data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, key, value):
        parts = key.split(".")
        node = self.data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value


class TestRouterSections(unittest.TestCase):
    """One router per section: `model.main` for the agent, `model.sub` for a child."""

    def _config(self):
        return _DictConfig({"model": {
            "main": {"provider": "lmstudio", "name": "big",
                     "base_url": "http://main:1234/v1"},
            "sub": {"provider": "lmstudio", "name": "small",
                    "base_url": "http://sub:1234/v1"},
        }})

    def test_each_router_reads_and_writes_only_its_own_block(self):
        from agent.router import ModelRouter

        config = self._config()
        routers = {}
        for section, name, url in (("model.main", "big", "http://main:1234/v1"),
                                   ("model.sub", "small", "http://sub:1234/v1")):
            router = ModelRouter(config=config, section=section)
            assert router.initialize() == (True, None)
            assert (router.model_name, router._base_url) == (name, url), section
            routers[section] = router

        routers["model.sub"].model_name = "renamed"
        routers["model.sub"].temperature = 0.2
        assert config.get("model.sub.name") == "renamed"
        assert config.get("model.sub.temperature") == 0.2
        assert config.get("model.main.name") == "big"
        assert config.get("model.main.temperature") is None
