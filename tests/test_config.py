"""Tests for camel.config."""

from __future__ import annotations

import pytest

from camel.config import (
    DEFAULT_TRACKED_PLAYERS,
    PLATFORM_TO_REGIONAL,
    Config,
    parse_riot_id,
    parse_tracked_players,
)


def test_parse_riot_id_preserves_spaces_and_strips_around_hash() -> None:
    p1 = parse_riot_id("goy manager#torah")
    p2 = parse_riot_id("  goy manager # torah  ")
    assert p1.game_name == "goy manager"
    assert p1.tag_line == "torah"
    assert p1.riot_id == "goy manager#torah"
    assert p2 == p1


@pytest.mark.parametrize("bad", ["", "NoTag", "#torah", "goy manager#"])
def test_parse_riot_id_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_riot_id(bad)


def test_parse_tracked_players_deduplicates_case_insensitively() -> None:
    players = parse_tracked_players(
        "HaterNoobIntAcc#4040, goy manager #torah, haternoobintacc#4040"
    )
    assert [p.riot_id for p in players] == [
        "HaterNoobIntAcc#4040",
        "goy manager#torah",
    ]


def test_platform_to_regional_routing() -> None:
    assert PLATFORM_TO_REGIONAL["la1"] == "americas"
    assert PLATFORM_TO_REGIONAL["na1"] == "americas"
    assert PLATFORM_TO_REGIONAL["euw1"] == "europe"
    assert PLATFORM_TO_REGIONAL["kr"] == "asia"
    assert PLATFORM_TO_REGIONAL["oc1"] == "sea"


def test_config_from_env_defaults_and_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("camel.config.load_dotenv", lambda: None)
    monkeypatch.setenv("RIOT_API_KEY", "RGAPI-test")
    monkeypatch.setenv("DISCORD_TOKEN", "disc-token")
    monkeypatch.setenv("DISCORD_CHANNEL_ID", "999888777")
    monkeypatch.delenv("TRACKED_PLAYERS", raising=False)
    monkeypatch.setenv("RIOT_PLATFORM", "LA1")
    monkeypatch.setenv("POLL_INTERVAL_SECONDS", "5")
    monkeypatch.setenv("RECENT_MATCHES_PER_PLAYER", "99")
    monkeypatch.setenv("MAX_MATCH_FETCHES_PER_GAME", "999")

    cfg = Config.from_env(require_discord=True)
    assert cfg.riot_platform == "la1"
    assert cfg.riot_regional == "americas"
    assert tuple(p.riot_id for p in cfg.tracked_players) == DEFAULT_TRACKED_PLAYERS
    assert cfg.poll_interval_seconds == 15
    assert cfg.recent_matches_per_player == 10
    assert cfg.max_match_fetches_per_game == 60


def test_config_from_env_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("camel.config.load_dotenv", lambda: None)
    monkeypatch.delenv("RIOT_API_KEY", raising=False)
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    monkeypatch.delenv("DISCORD_CHANNEL_ID", raising=False)

    with pytest.raises(ValueError, match="RIOT_API_KEY"):
        Config.from_env(require_discord=False)

    monkeypatch.setenv("RIOT_API_KEY", "RGAPI-test")
    with pytest.raises(ValueError, match="DISCORD_TOKEN"):
        Config.from_env(require_discord=True)

    monkeypatch.setenv("RIOT_PLATFORM", "invalid1")
    with pytest.raises(ValueError, match="Unsupported RIOT_PLATFORM"):
        Config.from_env(require_discord=False)
