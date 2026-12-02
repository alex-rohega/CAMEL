"""Tests for camel.storage."""

from __future__ import annotations

from pathlib import Path

import pytest

from camel.models import (
    LiveGame,
    LiveParticipant,
    MatchOutcome,
    PlayerMatchResult,
    RiotAccount,
)
from camel.predictor import predict_game
from camel.storage import PredictionStore


def _sample_prediction(game_id: int, *, blue_tracked: bool = True, both_same_team: bool = False):
    participants = tuple(
        [
            LiveParticipant(
                f"b{i}",
                "HaterNoobIntAcc#4040" if i == 0 else ("goy manager#torah" if (i == 1 and both_same_team) else f"B{i}#LA1"),
                100,
                i + 1,
                "Akshan" if i == 0 else "Champ",
            )
            for i in range(5)
        ]
        + [
            LiveParticipant(
                f"r{i}",
                "goy manager#torah" if (i == 0 and not both_same_team and not blue_tracked) else f"R{i}#LA1",
                200,
                i + 10,
                "Rengar",
            )
            for i in range(5)
        ]
    )
    game = LiveGame(
        numeric_game_id=game_id,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=11,
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=120,
        participants=participants,
    )
    tracked = {"b0": "HaterNoobIntAcc#4040"}
    if both_same_team:
        tracked["b1"] = "goy manager#torah"
    elif not blue_tracked:
        tracked = {"r0": "goy manager#torah"}
    return predict_game(game, tracked, {}, {}, {})


def test_account_cache_roundtrip(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "nested" / "camel.db")
    acc = RiotAccount(puuid="puuid-123", game_name="goy manager", tag_line="torah")
    store.upsert_account(acc, "la1", api_key_hash="key_v1")

    cached = store.get_cached_account("GOY MANAGER#TORAH", "la1", api_key_hash="key_v1")
    assert cached == acc
    assert store.get_cached_account("goy manager#torah", "na1", api_key_hash="key_v1") is None
    assert store.get_cached_account("goy manager#torah", "la1", api_key_hash="key_v2") is None

    acc_v2 = RiotAccount(puuid="puuid-456", game_name="goy manager", tag_line="torah")
    store.upsert_account(acc_v2, "la1", api_key_hash="key_v2")
    assert store.get_cached_account("goy manager#torah", "la1", api_key_hash="key_v2") == acc_v2
    store.close()


def test_prediction_resolution_remake_expiry_and_stats(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "camel.db")

    # Game 1: Blue predicted (SR bias > 0.5), Blue wins -> hit
    p1 = _sample_prediction(101)
    assert p1.predicted_winner_team == 100
    store.save_prediction(p1, created_at="2026-12-01T10:00:00+00:00")
    assert store.has_prediction("LA1_101")
    store.update_message_ref("LA1_101", channel_id=111, message_id=222)

    rec1 = store.resolve_prediction(
        MatchOutcome(
            game_id="LA1_101",
            status="RESOLVED",
            winning_team_id=100,
            game_duration_sec=1800,
            player_results=(
                PlayerMatchResult("HaterNoobIntAcc#4040", "b0", 100, "Akshan", True, 10, 2, 5),
            ),
        ),
        resolved_at="2026-12-01T10:35:00+00:00",
    )
    assert rec1 is not None
    assert rec1.channel_id == 111
    assert rec1.message_id == 222
    assert rec1.prediction_correct is True
    assert rec1.brier_score == pytest.approx((p1.blue_win_prob - 1.0) ** 2)

    # Game 2: Blue predicted, Red wins -> miss
    p2 = _sample_prediction(102, both_same_team=True)
    store.save_prediction(p2, created_at="2026-12-01T11:00:00+00:00")
    rec2 = store.resolve_prediction(
        MatchOutcome(
            game_id="LA1_102",
            status="RESOLVED",
            winning_team_id=200,
            game_duration_sec=2000,
        ),
        resolved_at="2026-12-01T11:40:00+00:00",
    )
    assert rec2 is not None
    assert rec2.prediction_correct is False
    assert rec2.brier_score == pytest.approx((p2.blue_win_prob - 0.0) ** 2)

    # Game 3: Remake -> excluded from accuracy & brier
    p3 = _sample_prediction(103, blue_tracked=False)
    store.save_prediction(p3, created_at="2026-12-01T12:00:00+00:00")
    rec3 = store.resolve_prediction(
        MatchOutcome(
            game_id="LA1_103",
            status="REMAKE",
            winning_team_id=None,
            game_duration_sec=180,
        ),
        resolved_at="2026-12-01T12:05:00+00:00",
    )
    assert rec3 is not None
    assert rec3.status == "REMAKE"
    assert rec3.prediction_correct is None
    assert rec3.brier_score is None

    # Game 4: Expired
    p4 = _sample_prediction(104)
    store.save_prediction(p4, created_at="2026-12-01T13:00:00+00:00")
    store.mark_expired("LA1_104", resolved_at="2026-12-01T15:05:00+00:00")

    stats = store.get_accuracy_stats()
    assert stats.total_predictions == 4
    assert stats.resolved_count == 2
    assert stats.remake_count == 1
    assert stats.expired_count == 1
    assert stats.correct_count == 1
    assert stats.accuracy == pytest.approx(0.5)
    assert stats.current_streak == -1  # game 2 (newest resolved) missed

    by_player = {ps.riot_id: ps for ps in stats.per_player}
    assert by_player["HaterNoobIntAcc#4040"].games == 2
    assert by_player["HaterNoobIntAcc#4040"].actual_wins == 1
    assert by_player["goy manager#torah"].games == 1
    assert by_player["goy manager#torah"].actual_wins == 0

    recent = store.get_recent_predictions(limit=2)
    assert [r.game_id for r in recent] == ["LA1_104", "LA1_103"]
    store.close()


def test_empirical_champion_ingestion_and_lookup(tmp_path: Path) -> None:
    store = PredictionStore(tmp_path / "camel.db")
    dto = {
        "metadata": {"matchId": "LA1_555"},
        "info": {
            "gameDuration": 1850,
            "gameVersion": "16.4.650.1234",
            "participants": [
                {"championId": 166, "teamId": 100, "win": True},
                {"championId": 107, "teamId": 100, "win": True},
                {"championId": 54, "teamId": 200, "win": False},
                {"championId": 222, "teamId": 200, "win": False},
            ],
        },
    }
    remake_dto = {
        "metadata": {"matchId": "LA1_556"},
        "info": {
            "gameDuration": 180,
            "gameVersion": "16.4.650.1234",
            "participants": [
                {"championId": 166, "teamId": 100, "win": False},
                {"championId": 54, "teamId": 200, "win": True},
            ],
        },
    }

    assert store.ingest_match_dtos([dto, remake_dto]) == 1
    # Duplicate ingestion is idempotent
    assert store.ingest_match_dtos([dto]) == 0

    emp = store.get_empirical_champion_stats([166, 107, 54, 222])
    assert emp.patch == "16.4"
    assert emp.champ_records[166] == (1, 1)
    assert emp.champ_records[54] == (1, 0)
    assert emp.with_records[(107, 166)] == (1, 1)
    assert emp.vs_records[(166, 54)] == (1, 1)
    assert emp.vs_records[(54, 166)] == (1, 0)
    store.close()
