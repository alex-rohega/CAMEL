"""Tests for camel.riot_client using mocked aiohttp responses."""

from __future__ import annotations

from typing import Any

import pytest

from camel.models import LiveGame, LiveParticipant
from camel.rate_limiter import DualWindowRateLimiter
from camel.riot_client import RiotAuthError, RiotClient


class _FakeResponse:
    def __init__(
        self,
        status: int,
        payload: Any = None,
        text: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._payload = payload
        self._text = text
        self.headers = headers or {}
        self.reason = "OK" if status == 200 else "Error"

    async def json(self) -> Any:
        return self._payload

    async def text(self) -> str:
        return self._text

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


class _FakeSession:
    def __init__(self, handler) -> None:
        self.handler = handler
        self.closed = False
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, headers=None, params=None):
        del headers
        self.calls.append((url, params))
        return self.handler(url, params)

    async def close(self) -> None:
        self.closed = True


async def test_account_lookup_url_encodes_spaces_and_handles_auth_error() -> None:
    def handler(url: str, params):
        del params
        if "goy%20manager/torah" in url:
            return _FakeResponse(
                200, {"puuid": "p-goy", "gameName": "goy manager", "tagLine": "torah"}
            )
        return _FakeResponse(403, text="Forbidden")

    session = _FakeSession(handler)
    client = RiotClient(
        "RGAPI-test",
        "la1",
        "americas",
        session=session,  # type: ignore[arg-type]
        rate_limiter=DualWindowRateLimiter(100, 1.0, 1000, 10.0),
    )

    acc = await client.get_account_by_riot_id("goy manager", "torah")
    assert acc.puuid == "p-goy"
    assert acc.riot_id == "goy manager#torah"

    with pytest.raises(RiotAuthError):
        await client.get_account_by_riot_id("bad", "key")


async def test_spectator_and_mastery_404_and_429_retry() -> None:
    attempts = {"spec": 0}

    def handler(url: str, params):
        del params
        if "versions.json" in url:
            return _FakeResponse(200, ["14.23.1"])
        if "champion.json" in url:
            return _FakeResponse(200, {"data": {"Akshan": {"key": "166", "name": "Akshan"}}})
        if "active-games" in url:
            attempts["spec"] += 1
            if attempts["spec"] == 1:
                return _FakeResponse(429, text="Rate limit", headers={"Retry-After": "0.01"})
            return _FakeResponse(404, text="Not found")
        if "champion-masteries" in url:
            return _FakeResponse(404, text="No mastery")
        return _FakeResponse(404)

    session = _FakeSession(handler)
    client = RiotClient(
        "RGAPI-test",
        "la1",
        "americas",
        session=session,  # type: ignore[arg-type]
        rate_limiter=DualWindowRateLimiter(100, 1.0, 1000, 10.0),
    )

    assert await client.get_active_game("p1") is None
    assert attempts["spec"] == 2
    mastery = await client.get_champion_mastery("p1", 166)
    assert mastery.champion_points == 0


async def test_fetch_lobby_context_deduplicates_skips_remakes_and_caps_fetches() -> None:
    match_fetches: list[str] = []

    def handler(url: str, params):
        del params
        if "/lol/league/v4/" in url:
            return _FakeResponse(200, [])
        if "/lol/champion-mastery/v4/" in url:
            return _FakeResponse(200, {"championLevel": 7, "championPoints": 120000})
        if "/ids" in url:
            if "p1" in url:
                return _FakeResponse(200, ["LA1_M1", "LA1_M2", "LA1_REMAKE"])
            return _FakeResponse(200, ["LA1_M1", "LA1_M3"])
        if "/matches/LA1_M1" in url:
            match_fetches.append("LA1_M1")
            return _FakeResponse(
                200,
                {
                    "info": {
                        "gameDuration": 1800,
                        "gameCreation": 2000,
                        "gameVersion": "16.4.1.1",
                        "participants": [
                            {"puuid": "p1", "teamId": 100, "teamPosition": "MIDDLE", "win": True, "kills": 8, "deaths": 2, "assists": 4, "championId": 166},
                            {"puuid": "p2", "teamId": 100, "teamPosition": "JUNGLE", "win": True, "kills": 6, "deaths": 1, "assists": 8, "championId": 107},
                        ],
                    }
                },
            )
        if "/matches/LA1_M2" in url:
            match_fetches.append("LA1_M2")
            return _FakeResponse(
                200,
                {
                    "info": {
                        "gameDuration": 1900,
                        "gameCreation": 1000,
                        "gameVersion": "16.4.1.1",
                        "participants": [
                            {"puuid": "p1", "teamId": 100, "teamPosition": "MIDDLE", "win": False, "kills": 2, "deaths": 5, "assists": 3, "championId": 166},
                        ],
                    }
                },
            )
        if "/matches/LA1_REMAKE" in url:
            match_fetches.append("LA1_REMAKE")
            return _FakeResponse(
                200,
                {
                    "info": {
                        "gameDuration": 180,
                        "gameCreation": 3000,
                        "participants": [
                            {"puuid": "p1", "win": False, "kills": 0, "deaths": 0, "assists": 0, "championId": 166},
                        ],
                    }
                },
            )
        if "/matches/LA1_M3" in url:
            match_fetches.append("LA1_M3")
            return _FakeResponse(200, {"info": {"gameDuration": 1700, "gameCreation": 1500, "participants": []}})
        return _FakeResponse(404)

    session = _FakeSession(handler)
    client = RiotClient(
        "RGAPI-test",
        "la1",
        "americas",
        session=session,  # type: ignore[arg-type]
        rate_limiter=DualWindowRateLimiter(100, 1.0, 1000, 10.0),
    )

    game = LiveGame(
        numeric_game_id=10,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=11,
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=60,
        participants=(
            LiveParticipant("p1", "HaterNoobIntAcc#4040", 100, 166, "Akshan"),
            LiveParticipant("p2", "goy manager#torah", 100, 107, "Rengar"),
        ),
    )

    # Cap at 3 uncached match fetches -> LA1_M1, LA1_M2, LA1_REMAKE (skipping LA1_M3)
    lobby_ctx = await client.fetch_lobby_context(
        game, tracked_puuids={"p1"}, recent_per_player=3, max_match_fetches=3
    )
    recent_map = lobby_ctx.recent_map

    assert match_fetches == ["LA1_M1", "LA1_M2", "LA1_REMAKE"]
    # Remake excluded, so p1 has 2 games (newest M1=win, older M2=loss -> streak=+1)
    assert recent_map["p1"].games == 2
    assert recent_map["p1"].wins == 1
    assert recent_map["p1"].losses == 1
    assert recent_map["p1"].streak == 1
    assert recent_map["p1"].champ_games == 2
    assert recent_map["p1"].main_role == "MIDDLE"
    assert recent_map["p2"].games == 1
    # Ally pair p1 + p2 detected from M1
    assert len(lobby_ctx.relations.ally_pairs) == 1
    assert lobby_ctx.relations.ally_pairs[0][1].games == 1
    assert lobby_ctx.relations.ally_pairs[0][1].wins == 1
    assert len(lobby_ctx.fetched_matches) == 2
