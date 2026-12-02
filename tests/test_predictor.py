"""Tests for camel.predictor."""

from __future__ import annotations

import math

import pytest

from camel.champions import resolve_champion_profile
from camel.models import (
    ChampionMastery,
    LeagueEntry,
    LiveGame,
    LiveParticipant,
    LobbyRelations,
    PlayerPairHistory,
    RecentStats,
)
from camel.predictor import (
    infer_team_roles,
    league_entry_to_mmr,
    mastery_to_score,
    predict_game,
    recent_to_form_score,
    select_league_entry,
    shrunk_winrate,
)


def _make_participant(
    puuid: str | None,
    riot_id: str,
    team_id: int,
    champ_id: int = 1,
    champ_name: str = "Annie",
) -> LiveParticipant:
    return LiveParticipant(
        puuid=puuid,
        riot_id=riot_id,
        team_id=team_id,
        champion_id=champ_id,
        champion_name=champ_name,
    )


def _make_5v5_game(*, map_id: int = 11, queue_id: int = 420) -> LiveGame:
    participants = tuple(
        [_make_participant(f"b{i}", f"Blue{i}#LA1", 100, i + 1, f"ChampB{i}") for i in range(5)]
        + [_make_participant(f"r{i}", f"Red{i}#LA1", 200, i + 10, f"ChampR{i}") for i in range(5)]
    )
    return LiveGame(
        numeric_game_id=123456,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=queue_id,
        queue_name="Ranked Solo/Duo",
        map_id=map_id,
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=120,
        participants=participants,
    )


def test_mmr_monotonic_from_iron_to_challenger() -> None:
    tiers = [
        ("IRON", "IV", 0),
        ("IRON", "I", 50),
        ("SILVER", "II", 20),
        ("DIAMOND", "I", 99),
        ("MASTER", "", 0),
        ("MASTER", "", 180),
        ("GRANDMASTER", "", 450),
        ("CHALLENGER", "", 900),
    ]
    scores = [
        league_entry_to_mmr(
            LeagueEntry("RANKED_SOLO_5x5", tier, rank, lp, 50, 50)
        )
        for tier, rank, lp in tiers
    ]
    assert scores == sorted(scores)
    assert len(set(scores)) == len(scores)


def test_empirical_bayes_shrunk_winrate() -> None:
    # 100% WR over 2 games shrinks heavily toward 50%
    small = shrunk_winrate(2, 0, prior_games=20.0)
    large = shrunk_winrate(120, 80, prior_games=20.0)
    assert 0.50 < small < 0.56
    assert 0.58 < large < 0.60


def test_select_league_entry_prefers_matching_queue() -> None:
    solo = LeagueEntry("RANKED_SOLO_5x5", "MASTER", "", 200, 60, 40)
    flex = LeagueEntry("RANKED_FLEX_SR", "EMERALD", "II", 50, 20, 15)
    assert select_league_entry([flex, solo], 420) == solo
    assert select_league_entry([flex, solo], 440) == flex
    assert select_league_entry([flex], 420) == flex
    assert select_league_entry([], 420) is None


def test_unranked_imputation_uses_lobby_median() -> None:
    game = _make_5v5_game(map_id=12)  # neutral map
    master = LeagueEntry("RANKED_SOLO_5x5", "MASTER", "", 100, 50, 50)
    league_map = {
        f"b{i}": [master] for i in range(5)
    } | {
        f"r{i}": [master] for i in range(4)
    }
    # r4 is unranked -> imputed to Master 100 LP median
    result = predict_game(
        game,
        tracked_puuid_to_label={"b0": "Blue0#LA1"},
        league_map=league_map,
        mastery_map={},
        recent_map={},
    )
    assert result.blue_win_prob == pytest.approx(0.5, abs=1e-6)
    red4 = next(a for a in result.red_players if a.participant.puuid == "r4")
    assert red4.mmr_imputed is True
    assert red4.mmr_score == pytest.approx(2900.0)


def test_symmetry_and_sr_side_prior() -> None:
    sr_game = _make_5v5_game(map_id=11)
    neutral_game = _make_5v5_game(map_id=12)
    even_entry = LeagueEntry("RANKED_SOLO_5x5", "MASTER", "", 100, 50, 50)
    league_map = {p.puuid: [even_entry] for p in sr_game.participants if p.puuid}

    neutral_res = predict_game(neutral_game, {"b0": "Blue0#LA1"}, league_map, {}, {})
    assert neutral_res.blue_win_prob == pytest.approx(0.5, abs=1e-6)

    sr_res = predict_game(sr_game, {"b0": "Blue0#LA1"}, league_map, {}, {})
    assert sr_res.blue_win_prob > 0.5
    assert sr_res.blue_win_prob + sr_res.red_win_prob == pytest.approx(1.0)


def test_feature_monotonicity_and_clamping() -> None:
    game = _make_5v5_game(map_id=11)
    strong_entry = LeagueEntry("RANKED_SOLO_5x5", "CHALLENGER", "", 1200, 300, 100, hot_streak=True)
    weak_entry = LeagueEntry("RANKED_SOLO_5x5", "IRON", "IV", 0, 10, 90)
    league_map = {
        **{f"b{i}": [strong_entry] for i in range(5)},
        **{f"r{i}": [weak_entry] for i in range(5)},
    }
    mastery_map = {
        **{f"b{i}": ChampionMastery(i + 1, 7, 1_500_000) for i in range(5)},
        **{f"r{i}": ChampionMastery(i + 10, 1, 0) for i in range(5)},
    }
    recent_map = {
        **{f"b{i}": RecentStats(5, 5, 0, 6.0, 5, 5, 5) for i in range(5)},
        **{f"r{i}": RecentStats(5, 0, 5, 0.8, -5, 2, 0) for i in range(5)},
    }

    res = predict_game(game, {"b0": "Blue0#LA1"}, league_map, mastery_map, recent_map)
    assert res.blue_win_prob == pytest.approx(0.92)
    assert res.red_win_prob == pytest.approx(0.08)
    assert math.isclose(
        sum(f.prob_impact for f in res.factors),
        res.blue_win_prob - 0.5,
        abs_tol=1e-6,
    )


def test_matchup_classification_solo_same_team_and_head_to_head() -> None:
    game = _make_5v5_game()
    solo = predict_game(game, {"b0": "HaterNoobIntAcc#4040"}, {}, {}, {})
    assert solo.matchup_type == "solo"
    assert len(solo.tracked_predictions) == 1

    same_team = predict_game(
        game,
        {"b0": "HaterNoobIntAcc#4040", "b1": "goy manager#torah"},
        {},
        {},
        {},
    )
    assert same_team.matchup_type == "same_team"
    assert len(same_team.tracked_predictions) == 2

    h2h = predict_game(
        game,
        {"b0": "HaterNoobIntAcc#4040", "r0": "goy manager#torah"},
        {},
        {},
        {},
    )
    assert h2h.matchup_type == "head_to_head"
    assert len(h2h.tracked_predictions) == 2


def test_non_standard_mode_handled_gracefully() -> None:
    arena_game = LiveGame(
        numeric_game_id=999,
        platform_id="LA1",
        game_mode="CHERRY",
        game_type="MATCHED_GAME",
        queue_id=1700,
        queue_name="Arena",
        map_id=30,
        game_start_time_ms=0,
        game_length_sec=0,
        participants=(
            _make_participant("b0", "HaterNoobIntAcc#4040", 0, 1, "Akshan"),
            _make_participant("r0", "goy manager#torah", 0, 2, "Rengar"),
        ),
    )
    res = predict_game(
        arena_game,
        {"b0": "HaterNoobIntAcc#4040", "r0": "goy manager#torah"},
        {},
        {},
        {},
    )
    assert res.supported_mode is False
    assert res.blue_win_prob == 0.5
    assert res.red_win_prob == 0.5


def test_mastery_and_recent_form_helpers() -> None:
    low_m = mastery_to_score(ChampionMastery(1, 1, 0), RecentStats())
    high_m = mastery_to_score(ChampionMastery(1, 7, 500_000), RecentStats(champ_games=4, champ_wins=4))
    assert high_m > low_m

    hot = recent_to_form_score(
        RecentStats(5, 5, 0, 5.0, 5),
        LeagueEntry("RANKED_SOLO_5x5", "MASTER", "", 100, 10, 5, hot_streak=True),
    )
    cold = recent_to_form_score(RecentStats(5, 0, 5, 1.0, -4), None)
    assert hot > 0 > cold


def test_team_and_enemy_champions_shift_prediction_with_identical_players() -> None:
    even_entry = LeagueEntry("RANKED_SOLO_5x5", "MASTER", "", 200, 100, 100)
    # Blue: Malphite / Rammus / Orianna / Varus / Braum (strong anti-AD + balanced comp)
    # Red: Akshan / Kha'Zix / Zed / Draven / Talon (all-AD, no frontline)
    blue_champs = [(54, "Malphite"), (33, "Rammus"), (61, "Orianna"), (110, "Varus"), (201, "Braum")]
    red_champs = [(166, "Akshan"), (121, "Kha'Zix"), (238, "Zed"), (119, "Draven"), (91, "Talon")]

    participants = tuple(
        [LiveParticipant(f"b{i}", f"B{i}#LA1", 100, cid, cname) for i, (cid, cname) in enumerate(blue_champs)]
        + [LiveParticipant(f"r{i}", f"R{i}#LA1", 200, cid, cname) for i, (cid, cname) in enumerate(red_champs)]
    )
    game = LiveGame(
        numeric_game_id=4242,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=12,  # neutral map
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=100,
        participants=participants,
    )
    league_map = {p.puuid: [even_entry] for p in participants if p.puuid}
    res = predict_game(game, {"b0": "B0#LA1"}, league_map, {}, {})
    assert res.blue_win_prob > 0.57
    assert res.blue_comp is not None and res.red_comp is not None
    assert len(res.factors) == 7
    assert math.isclose(
        sum(f.prob_impact for f in res.factors),
        res.blue_win_prob - 0.5,
        abs_tol=1e-6,
    )

    # Swap drafts -> probability mirrors around 0.50 on neutral map
    swapped_participants = tuple(
        [LiveParticipant(f"b{i}", f"B{i}#LA1", 100, cid, cname) for i, (cid, cname) in enumerate(red_champs)]
        + [LiveParticipant(f"r{i}", f"R{i}#LA1", 200, cid, cname) for i, (cid, cname) in enumerate(blue_champs)]
    )
    swapped_game = LiveGame(
        numeric_game_id=4243,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=12,
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=100,
        participants=swapped_participants,
    )
    swapped_res = predict_game(swapped_game, {"b0": "B0#LA1"}, league_map, {}, {})
    assert res.blue_win_prob + swapped_res.blue_win_prob == pytest.approx(1.0, abs=1e-6)


def test_role_inference_difficulty_mastery_and_lobby_relations() -> None:
    blue_parts = (
        LiveParticipant("b0", "Top#LA1", 100, 122, "Darius", spell1_id=4, spell2_id=12),
        LiveParticipant("b1", "Jgl#LA1", 100, 107, "Rengar", spell1_id=4, spell2_id=11),
        LiveParticipant("b2", "Mid#LA1", 100, 268, "Azir", spell1_id=4, spell2_id=12),
        LiveParticipant("b3", "Adc#LA1", 100, 222, "Jinx", spell1_id=4, spell2_id=7),
        LiveParticipant("b4", "Sup#LA1", 100, 412, "Thresh", spell1_id=4, spell2_id=3),
    )
    red_parts = (
        LiveParticipant("r0", "RTop#LA1", 200, 122, "Darius", spell1_id=4, spell2_id=12),
        LiveParticipant("r1", "RJgl#LA1", 200, 107, "Rengar", spell1_id=4, spell2_id=11),
        LiveParticipant("r2", "RMid#LA1", 200, 268, "Azir", spell1_id=4, spell2_id=12),
        LiveParticipant("r3", "RAdc#LA1", 200, 222, "Jinx", spell1_id=4, spell2_id=7),
        LiveParticipant("r4", "RSup#LA1", 200, 412, "Thresh", spell1_id=4, spell2_id=3),
    )
    profiles = {
        p.champion_id: resolve_champion_profile(p.champion_id, p.champion_name)
        for p in (*blue_parts, *red_parts)
    }
    recent_map = {
        "b2": RecentStats(5, 4, 1, 3.0, 2, role_counts=(("MIDDLE", 4), ("TOP", 1))),
        "r2": RecentStats(5, 4, 1, 3.0, 2, role_counts=(("BOTTOM", 5),)),  # off-role mid
    }
    roles = infer_team_roles(blue_parts, profiles, recent_map, map_id=11)
    assert roles["b0"] == "TOP"
    assert roles["b1"] == "JUNGLE"
    assert roles["b2"] == "MIDDLE"
    assert roles["b3"] == "BOTTOM"
    assert roles["b4"] == "UTILITY"

    # Azir (high difficulty) with 0 mastery off-role vs Garen (low difficulty) on-role
    azir_prof = profiles[268]
    garen_prof = resolve_champion_profile(86, "Garen")
    assert mastery_to_score(ChampionMastery(268, 1, 500), RecentStats(), profile=azir_prof, on_main_role=False) < (
        mastery_to_score(ChampionMastery(86, 1, 500), RecentStats(), profile=garen_prof, on_main_role=True)
    )

    game = LiveGame(
        numeric_game_id=9988,
        platform_id="LA1",
        game_mode="CLASSIC",
        game_type="MATCHED_GAME",
        queue_id=420,
        queue_name="Ranked Solo/Duo",
        map_id=11,
        game_start_time_ms=1_700_000_000_000,
        game_length_sec=60,
        participants=(*blue_parts, *red_parts),
    )
    relations = LobbyRelations(
        ally_pairs=((100, PlayerPairHistory("b1", "b2", games=4, wins=4)),),
        enemy_pairs=(PlayerPairHistory("b0", "r0", games=3, wins=3),),
    )
    res_with_rel = predict_game(
        game,
        {"b1": "Jgl#LA1"},
        {},
        {},
        recent_map,
        lobby_relations=relations,
    )
    res_no_rel = predict_game(
        game,
        {"b1": "Jgl#LA1"},
        {},
        {},
        recent_map,
        lobby_relations=None,
    )
    assert res_with_rel.blue_win_prob > res_no_rel.blue_win_prob
    assert any("off-role" in note.lower() for note in res_with_rel.draft_notes)
    assert any("duo" in note.lower() for note in res_with_rel.draft_notes)

