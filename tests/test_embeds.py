"""Tests for camel.embeds."""

from __future__ import annotations

from pathlib import Path

from camel.embeds import (
    build_accuracy_embed,
    build_history_embed,
    build_live_prediction_embed,
    build_post_game_embed,
    build_status_embed,
    format_prob_bar,
)
from camel.models import (
    AccuracyStats,
    ChampionMastery,
    LeagueEntry,
    LiveGame,
    LiveParticipant,
    MatchOutcome,
    PlayerMatchResult,
    TrackedPlayerStats,
)
from camel.predictor import predict_game
from camel.storage import PredictionStore


def _make_prediction(matchup: str, *, loading: bool = False):
    participants = tuple(
        [
            LiveParticipant(
                "p1" if i == 0 else ("p2" if (i == 1 and matchup == "same_team") else f"b{i}"),
                "HaterNoobIntAcc#4040"
                if i == 0
                else ("goy manager#torah" if (i == 1 and matchup == "same_team") else f"Blue{i}#LA1"),
                100,
                166 if i == 0 else 10 + i,
                "Akshan" if i == 0 else "Darius",
            )
            for i in range(5)
        ]
        + [
            LiveParticipant(
                "p2" if (i == 0 and matchup == "head_to_head") else f"r{i}",
                "goy manager#torah"
                if (i == 0 and matchup == "head_to_head")
                else f"Red{i}#LA1",
                200,
                107 if i == 0 else 20 + i,
                "Rengar" if i == 0 else "Garen",
            )
            for i in range(5)
        ]
    )
    game = LiveGame(
        numeric_game_id=888,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=11,
        game_start_time_ms=0 if loading else 1_700_000_000_000,
        game_length_sec=0 if loading else 325,
        participants=participants,
    )
    tracked = {"p1": "HaterNoobIntAcc#4040"}
    if matchup in ("same_team", "head_to_head"):
        tracked["p2"] = "goy manager#torah"
    leagues = {
        "p1": [LeagueEntry("RANKED_SOLO_5x5", "GRANDMASTER", "", 510, 100, 80)],
        "p2": [LeagueEntry("RANKED_SOLO_5x5", "MASTER", "", 210, 75, 65)],
    }
    masteries = {"p1": ChampionMastery(166, 7, 250_000)}
    return predict_game(game, tracked, leagues, masteries, {})


def test_format_prob_bar_length() -> None:
    bar = format_prob_bar(0.72)
    assert len(bar) == 10
    assert bar.count("🟦") == 7
    assert bar.count("🟥") == 3


def test_live_prediction_embeds_within_discord_limits() -> None:
    for mode in ("solo", "same_team", "head_to_head"):
        pred = _make_prediction(mode, loading=(mode == "solo"))
        embed = build_live_prediction_embed(pred)
        assert embed.title is not None and len(embed.title) <= 256
        assert len(embed.fields) in (3, 4)
        for field in embed.fields:
            assert len(field.value) <= 1024
        assert len(embed) <= 6000
        if mode == "solo":
            assert "Loading screen" in (embed.description or "")
        if mode == "head_to_head":
            assert "Head-to-Head" in embed.title


def test_post_game_status_accuracy_and_history_embeds(tmp_path: Path) -> None:
    pred = _make_prediction("head_to_head")
    store = PredictionStore(tmp_path / "camel.db")
    store.save_prediction(pred)
    outcome = MatchOutcome(
        game_id="LA1_888",
        status="RESOLVED",
        winning_team_id=100,
        game_duration_sec=1840,
        player_results=(
            PlayerMatchResult("HaterNoobIntAcc#4040", "p1", 100, "Akshan", True, 9, 2, 6),
            PlayerMatchResult("goy manager#torah", "p2", 200, "Rengar", False, 5, 7, 3),
        ),
    )
    record = store.resolve_prediction(outcome)
    assert record is not None
    stats = store.get_accuracy_stats()

    post_embed = build_post_game_embed(record, outcome, stats)
    assert "LA1_888" in (post_embed.footer.text or "")
    assert any("Akshan" in f.value and "Rengar" in f.value for f in post_embed.fields)

    remake_outcome = MatchOutcome("LA1_888", "REMAKE", None, 170, ())
    remake_embed = build_post_game_embed(record, remake_outcome, stats)
    assert "Remake" in (remake_embed.title or "")

    status_embed = build_status_embed(
        [
            {
                "riot_id": "HaterNoobIntAcc#4040",
                "in_game": True,
                "queue_name": "Ranked Solo/Duo",
                "champion_name": "Akshan",
                "elapsed": "05:25",
                "rank": "Grandmaster 510 LP",
                "winrate": "55.6% over 180g",
            },
            {
                "riot_id": "goy manager#torah",
                "in_game": False,
                "rank": "Master 210 LP",
                "winrate": "53.6% over 140g",
            },
        ]
    )
    assert len(status_embed.fields) == 2

    acc_embed = build_accuracy_embed(
        AccuracyStats(
            total_predictions=1,
            pending_count=0,
            resolved_count=1,
            remake_count=0,
            expired_count=0,
            correct_count=1,
            accuracy=1.0,
            avg_brier_score=0.18,
            current_streak=1,
            per_player=(TrackedPlayerStats("HaterNoobIntAcc#4040", 1, 1, 0.58, 1),),
        )
    )
    assert "0.25 = coin flip" in (acc_embed.description or "")

    hist_embed = build_history_embed(store.get_recent_predictions(10))
    assert "HaterNoobIntAcc#4040" in (hist_embed.description or "")
    store.close()


def test_long_roster_and_draft_insights_respect_discord_limits() -> None:
    from camel.models import RecentStats

    participants = tuple(
        [
            LiveParticipant(
                f"b{i}",
                f"VeryLongPlayerName{i}#LONGTAG",
                100,
                [54, 33, 61, 110, 201][i],
                ["Malphite", "Rammus", "Orianna", "Varus", "Braum"][i],
                spell1_id=4,
                spell2_id=[12, 11, 12, 7, 3][i],
            )
            for i in range(5)
        ]
        + [
            LiveParticipant(
                f"r{i}",
                f"VeryLongEnemyName{i}#LONGTAG",
                200,
                [166, 121, 238, 119, 91][i],
                ["Akshan", "Kha'Zix", "Zed", "Draven", "Talon"][i],
                spell1_id=4,
                spell2_id=[12, 11, 12, 7, 3][i],
            )
            for i in range(5)
        ]
    )
    game = LiveGame(
        numeric_game_id=9001,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=11,
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=400,
        participants=participants,
    )
    leagues = {
        p.puuid: [LeagueEntry("RANKED_SOLO_5x5", "GRANDMASTER", "", 640, 120, 90)]
        for p in participants
        if p.puuid
    }
    recents = {
        "b0": RecentStats(5, 5, 0, 4.5, 5, role_counts=(("BOTTOM", 4),)),  # triggers ⚠️Fill
        "r0": RecentStats(5, 0, 5, 1.1, -4, role_counts=(("TOP", 5),)),
    }
    pred = predict_game(game, {"b0": "VeryLongPlayerName0#LONGTAG"}, leagues, {}, recents)
    embed = build_live_prediction_embed(pred)
    assert len(embed) <= 6000
    for field in embed.fields:
        assert len(field.value) <= 1024
    assert any(field.name == "Draft & Matchup Insights" for field in embed.fields)
    blue_field = next(f for f in embed.fields if f.name.startswith("🟦 Blue Team"))
    assert "⚠️Fill" in blue_field.value
    assert "🔥" in blue_field.value
