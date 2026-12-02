"""Async tests for camel.monitor."""

from __future__ import annotations

from pathlib import Path

from camel.config import Config, TrackedPlayerConfig
from camel.models import (
    ChampionMastery,
    LiveGame,
    LiveParticipant,
    LobbyContext,
    RiotAccount,
)
from camel.monitor import GameMonitor
from camel.riot_client import RiotAuthError
from camel.storage import PredictionStore


class FakeRiotClient:
    def __init__(self) -> None:
        self.accounts = {
            ("HaterNoobIntAcc", "4040"): RiotAccount("p1", "HaterNoobIntAcc", "4040"),
            ("goy manager", "torah"): RiotAccount("p2", "goy manager", "torah"),
        }
        self.active_games: dict[str, LiveGame | None] = {}
        self.matches: dict[str, dict | None] = {}
        self.spectator_calls: list[str] = []
        self.raise_auth_error = False

    async def load_champions(self) -> dict[int, str]:
        return {166: "Akshan", 107: "Rengar"}

    def get_champion_name(self, champion_id: int) -> str:
        return {166: "Akshan", 107: "Rengar"}.get(champion_id, f"Champion #{champion_id}")

    async def get_account_by_riot_id(self, game_name: str, tag_line: str) -> RiotAccount:
        if self.raise_auth_error:
            raise RiotAuthError(403, "Expired key")
        return self.accounts[(game_name, tag_line)]

    async def get_active_game(self, puuid: str) -> LiveGame | None:
        if self.raise_auth_error:
            raise RiotAuthError(403, "Expired key")
        self.spectator_calls.append(puuid)
        return self.active_games.get(puuid)

    async def fetch_lobby_context(self, game: LiveGame, **_: object) -> LobbyContext:
        masteries = {
            p.puuid: ChampionMastery(p.champion_id, 7, 150_000)
            for p in game.participants
            if p.puuid
        }
        return LobbyContext(league_map={}, mastery_map=masteries, recent_map={})

    async def get_match(self, match_id: str) -> dict | None:
        if self.raise_auth_error:
            raise RiotAuthError(403, "Expired key")
        return self.matches.get(match_id)


def _make_config(tmp_path: Path) -> Config:
    return Config(
        discord_token="token",
        discord_channel_id=12345,
        discord_guild_id=None,
        riot_api_key="RGAPI-test",
        riot_platform="la1",
        riot_regional="americas",
        tracked_players=(
            TrackedPlayerConfig("HaterNoobIntAcc", "4040"),
            TrackedPlayerConfig("goy manager", "torah"),
        ),
        poll_interval_seconds=60,
        recent_matches_per_player=5,
        max_match_fetches_per_game=25,
        db_path=tmp_path / "camel.db",
        log_level="INFO",
    )


def _make_game(
    game_id: int,
    *,
    p1_team: int | None = 100,
    p2_team: int | None = None,
) -> LiveGame:
    participants: list[LiveParticipant] = []
    for i in range(5):
        if i == 0 and p1_team == 100:
            participants.append(LiveParticipant("p1", "HaterNoobIntAcc#4040", 100, 166, "Akshan"))
        elif i == 1 and p2_team == 100:
            participants.append(LiveParticipant("p2", "goy manager#torah", 100, 107, "Rengar"))
        else:
            participants.append(LiveParticipant(f"b{i}", f"Blue{i}#LA1", 100, 10 + i, "Champ"))
    for i in range(5):
        if i == 0 and p2_team == 200:
            participants.append(LiveParticipant("p2", "goy manager#torah", 200, 107, "Rengar"))
        elif i == 1 and p1_team == 200:
            participants.append(LiveParticipant("p1", "HaterNoobIntAcc#4040", 200, 166, "Akshan"))
        else:
            participants.append(LiveParticipant(f"r{i}", f"Red{i}#LA1", 200, 20 + i, "Champ"))

    return LiveGame(
        numeric_game_id=game_id,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=11,
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=90,
        participants=tuple(participants),
    )


async def test_solo_alert_deduplication_and_postgame_resolution(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = PredictionStore(cfg.db_path)
    riot = FakeRiotClient()
    sent_predictions = []
    sent_outcomes = []

    async def on_pred(pred):
        sent_predictions.append(pred)
        return (12345, 999)

    async def on_outcome(rec, outcome, stats):
        sent_outcomes.append((rec, outcome, stats))

    monitor = GameMonitor(cfg, riot, store, on_prediction=on_pred, on_outcome=on_outcome)
    await monitor.resolve_tracked_players()

    game = _make_game(5001, p1_team=100, p2_team=None)
    riot.active_games["p1"] = game

    # First poll: emits 1 solo alert
    preds1, _ = await monitor.poll_once()
    assert len(preds1) == 1
    assert preds1[0].matchup_type == "solo"
    assert len(sent_predictions) == 1

    # Second poll while still in game: no duplicate alert
    preds2, _ = await monitor.poll_once()
    assert preds2 == []
    assert len(sent_predictions) == 1

    # Game finishes -> spectator returns None, Match-V5 returns win for Blue
    riot.active_games["p1"] = None
    riot.matches["LA1_5001"] = {
        "metadata": {"matchId": "LA1_5001"},
        "info": {
            "gameDuration": 1920,
            "gameVersion": "16.4.1.1",
            "teams": [{"teamId": 100, "win": True}, {"teamId": 200, "win": False}],
            "participants": [
                {
                    "puuid": "p1",
                    "teamId": 100,
                    "championId": 166,
                    "championName": "Akshan",
                    "win": True,
                    "kills": 12,
                    "deaths": 3,
                    "assists": 7,
                },
                {
                    "puuid": "r0",
                    "teamId": 200,
                    "championId": 20,
                    "championName": "Champ",
                    "win": False,
                    "kills": 3,
                    "deaths": 8,
                    "assists": 4,
                },
            ],
        },
    }

    _, resolved = await monitor.poll_once()
    assert len(resolved) == 1
    assert len(sent_outcomes) == 1
    rec, outcome, stats = sent_outcomes[0]
    assert rec.message_id == 999
    assert outcome.status == "RESOLVED"
    assert outcome.winning_team_id == 100
    assert stats.correct_count == 1
    emp = store.get_empirical_champion_stats([166, 20])
    assert emp.champ_records[166] == (1, 1)
    assert emp.vs_records[(166, 20)] == (1, 1)
    store.close()


async def test_merged_same_team_and_head_to_head_alerts(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = PredictionStore(cfg.db_path)
    riot = FakeRiotClient()
    sent_predictions = []

    async def on_pred(pred):
        sent_predictions.append(pred)
        return (12345, 777)

    monitor = GameMonitor(cfg, riot, store, on_prediction=on_pred)
    await monitor.resolve_tracked_players()

    # Same team lobby
    duo_game = _make_game(6001, p1_team=100, p2_team=100)
    riot.active_games["p1"] = duo_game
    riot.active_games["p2"] = duo_game

    preds, _ = await monitor.poll_once()
    assert len(preds) == 1
    assert preds[0].matchup_type == "same_team"
    assert len(preds[0].tracked_predictions) == 2
    # Short-circuited spectator check: only 1 call instead of 2
    assert riot.spectator_calls == ["p1"]

    # Head-to-head lobby
    riot.spectator_calls.clear()
    h2h_game = _make_game(6002, p1_team=100, p2_team=200)
    riot.active_games["p1"] = h2h_game
    riot.active_games["p2"] = h2h_game

    preds_h2h, _ = await monitor.poll_once()
    assert len(preds_h2h) == 1
    assert preds_h2h[0].matchup_type == "head_to_head"
    assert riot.spectator_calls == ["p1"]
    store.close()


async def test_remake_and_one_shot_auth_error(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = PredictionStore(cfg.db_path)
    riot = FakeRiotClient()
    auth_alerts = []
    outcomes = []

    async def on_auth(err):
        auth_alerts.append(err)

    async def on_outcome(rec, outcome, stats):
        outcomes.append((rec, outcome, stats))

    monitor = GameMonitor(cfg, riot, store, on_outcome=on_outcome, on_auth_error=on_auth)
    await monitor.resolve_tracked_players()

    game = _make_game(7001, p1_team=100)
    riot.active_games["p1"] = game
    await monitor.poll_once()

    riot.active_games["p1"] = None
    riot.matches["LA1_7001"] = {
        "info": {
            "gameDuration": 165,
            "teams": [{"teamId": 100, "win": False}, {"teamId": 200, "win": True}],
            "participants": [],
        }
    }
    await monitor.poll_once()
    assert len(outcomes) == 1
    assert outcomes[0][1].status == "REMAKE"
    assert store.get_accuracy_stats().remake_count == 1

    # Auth failure should only alert once until recovery
    riot.raise_auth_error = True
    await monitor.poll_once()
    await monitor.poll_once()
    assert len(auth_alerts) == 1

    riot.raise_auth_error = False
    await monitor.poll_once()
    riot.raise_auth_error = True
    await monitor.poll_once()
    assert len(auth_alerts) == 2
    store.close()
