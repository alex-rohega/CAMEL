"""Calibrated logistic win-probability engine for League of Legends lobbies."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from statistics import median

from camel.champions import (
    evaluate_draft_matchup,
    evaluate_team_composition,
    resolve_champion_profile,
)
from camel.models import (
    APEX_TIERS,
    VALID_ROLES,
    ChampionMastery,
    ChampionProfile,
    EmpiricalChampionStats,
    FactorContribution,
    LeagueEntry,
    LiveGame,
    LiveParticipant,
    LobbyRelations,
    MatchupType,
    PlayerAnalysis,
    PredictionResult,
    RecentStats,
    TrackedPlayerPrediction,
)

TIER_BASE_MMR: dict[str, float] = {
    "IRON": 0.0,
    "BRONZE": 400.0,
    "SILVER": 800.0,
    "GOLD": 1200.0,
    "PLATINUM": 1600.0,
    "EMERALD": 2000.0,
    "DIAMOND": 2400.0,
}

DIVISION_OFFSET: dict[str, float] = {
    "IV": 0.0,
    "III": 100.0,
    "II": 200.0,
    "I": 300.0,
}

DEFAULT_IMPUTED_MMR = 1600.0

SPELL_SMITE = 11
SPELL_HEAL = 7
SPELL_CLEANSE = 1
SPELL_EXHAUST = 3
SPELL_TELEPORT = 12


@dataclass(frozen=True)
class ModelWeights:
    """Calibrated weights for the logistic win-probability model."""

    w_mmr: float = 0.65
    w_season_wr: float = 0.40
    w_mastery_role: float = 0.45
    w_form_synergy: float = 0.35
    w_team_comp: float = 0.40
    w_champ_matchup: float = 0.45
    sr_blue_side_bias: float = 0.04
    season_prior_games: float = 20.0
    recent_prior_games: float = 4.0
    champ_prior_games: float = 6.0
    min_prob: float = 0.08
    max_prob: float = 0.92


DEFAULT_WEIGHTS = ModelWeights()


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _sigmoid(z: float) -> float:
    if z >= 0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def select_league_entry(
    entries: list[LeagueEntry], queue_id: int
) -> LeagueEntry | None:
    """Select the most relevant ranked entry for the live game's queue."""
    if not entries:
        return None
    preferred = "RANKED_FLEX_SR" if queue_id == 440 else "RANKED_SOLO_5x5"
    fallback = "RANKED_SOLO_5x5" if queue_id == 440 else "RANKED_FLEX_SR"
    by_queue = {entry.queue_type: entry for entry in entries}
    if preferred in by_queue:
        return by_queue[preferred]
    if fallback in by_queue:
        return by_queue[fallback]
    return entries[0]


def league_entry_to_mmr(entry: LeagueEntry) -> float:
    """Convert a LeagueEntry into a continuous LP-equivalent MMR score."""
    tier = entry.tier.upper()
    if tier in APEX_TIERS:
        return 2800.0 + float(max(0, entry.league_points))
    base = TIER_BASE_MMR.get(tier, DEFAULT_IMPUTED_MMR)
    div = DIVISION_OFFSET.get(entry.rank.upper(), 0.0)
    lp = _clamp(float(entry.league_points), 0.0, 100.0)
    return base + div + lp


def shrunk_winrate(wins: int, losses: int, prior_games: float) -> float:
    """Empirical Bayes winrate shrunk toward 50%."""
    total = max(0, wins) + max(0, losses)
    return (max(0, wins) + 0.5 * prior_games) / (total + prior_games)


def infer_team_roles(
    participants: tuple[LiveParticipant, ...] | list[LiveParticipant],
    profiles: dict[int, ChampionProfile],
    recent_map: dict[str, RecentStats],
    map_id: int,
) -> dict[str, str]:
    """Infer distinct 5v5 Summoner's Rift roles from spells, champion priors, and recent roles."""
    if map_id != 11 or len(participants) != 5:
        return {}

    keys = [p.puuid or p.riot_id for p in participants]
    if len(set(keys)) != len(keys):
        keys = [p.puuid or f"{p.riot_id}#{idx}" for idx, p in enumerate(participants)]

    assigned: dict[str, str] = {}
    remaining_indices = list(range(len(participants)))
    remaining_roles = list(VALID_ROLES)

    # Hard anchor: Smite uniquely identifies Jungler when exactly one player runs it.
    smite_indices = [
        idx
        for idx, p in enumerate(participants)
        if SPELL_SMITE in (p.spell1_id, p.spell2_id)
    ]
    if len(smite_indices) == 1:
        j_idx = smite_indices[0]
        assigned[keys[j_idx]] = "JUNGLE"
        remaining_indices.remove(j_idx)
        remaining_roles.remove("JUNGLE")

    def _role_score(idx: int, role: str) -> float:
        p = participants[idx]
        score = 0.0
        spells = (p.spell1_id, p.spell2_id)
        if role == "JUNGLE" and SPELL_SMITE in spells:
            score += 6.0
        elif role != "JUNGLE" and SPELL_SMITE in spells:
            score -= 4.0

        if role == "BOTTOM" and (SPELL_HEAL in spells or SPELL_CLEANSE in spells):
            score += 2.5
        if role == "UTILITY" and SPELL_EXHAUST in spells:
            score += 2.0
        if role in ("TOP", "MIDDLE") and SPELL_TELEPORT in spells:
            score += 1.2

        profile = profiles.get(p.champion_id)
        if profile is not None and profile.likely_roles:
            if role == profile.likely_roles[0]:
                score += 2.2
            elif role in profile.likely_roles:
                score += 1.2

        recent = recent_map.get(p.puuid) if p.puuid else None
        if recent is not None:
            role_hist = dict(recent.role_counts)
            total_roles = sum(role_hist.values())
            if total_roles > 0 and role in role_hist:
                score += 2.4 * (role_hist[role] / total_roles)
        return score

    best_perm: tuple[str, ...] | None = None
    best_total = -1e9
    for perm in itertools.permutations(remaining_roles):
        total = sum(_role_score(idx, role) for idx, role in zip(remaining_indices, perm))
        if total > best_total:
            best_total = total
            best_perm = perm

    if best_perm is not None:
        for idx, role in zip(remaining_indices, best_perm):
            assigned[keys[idx]] = role

    return assigned


def mastery_to_score(
    mastery: ChampionMastery,
    recent: RecentStats,
    champ_prior_games: float = 6.0,
    profile: ChampionProfile | None = None,
    on_main_role: bool | None = None,
) -> float:
    """Compute difficulty- and role-adjusted champion familiarity score."""
    points = max(0, mastery.champion_points)
    base = min(1.1, (math.log10(points + 1000.0) - 3.0) / 3.0)
    champ_adj = 0.0
    if recent.champ_games > 0:
        champ_losses = max(0, recent.champ_games - recent.champ_wins)
        champ_wr = shrunk_winrate(recent.champ_wins, champ_losses, champ_prior_games)
        champ_adj = _clamp((champ_wr - 0.5) * 0.6, -0.15, 0.15)

    diff_adj = 0.0
    if profile is not None and profile.difficulty > 0.5:
        excess_diff = (profile.difficulty - 0.5) / 0.5  # 0..1
        if points < 15_000:
            lack_factor = (15_000.0 - points) / 15_000.0
            diff_adj = -0.14 * excess_diff * lack_factor
        elif points >= 100_000:
            diff_adj = 0.06 * excess_diff

    role_adj = 0.0
    if on_main_role is True:
        role_adj = 0.04
    elif on_main_role is False:
        role_adj = -0.18 if points < 30_000 else -0.08

    return base + champ_adj + diff_adj + role_adj


def recent_to_form_score(
    recent: RecentStats,
    entry: LeagueEntry | None,
    recent_prior_games: float = 4.0,
) -> float:
    """Compute recent form score from recent WR, streak, hot_streak, and KDA."""
    wr_delta = 0.0
    kda_delta = 0.0
    if recent.games > 0:
        wr_delta = shrunk_winrate(recent.wins, recent.losses, recent_prior_games) - 0.5
        kda_delta = _clamp((recent.avg_kda - 2.2) * 0.015, -0.04, 0.04)

    if recent.streak > 0:
        streak_delta = min(0.06, 0.02 * recent.streak)
    elif recent.streak < 0:
        streak_delta = max(-0.075, 0.025 * recent.streak)
    else:
        streak_delta = 0.0

    hot_streak_bonus = 0.02 if (entry is not None and entry.hot_streak) else 0.0
    return wr_delta + streak_delta + hot_streak_bonus + kda_delta


def evaluate_lobby_relations(
    relations: LobbyRelations | None,
    riot_id_by_puuid: dict[str, str] | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Score detected teammate duo synergy and enemy rematch history (Blue - Red)."""
    if relations is None:
        return 0.0, ()

    names = riot_id_by_puuid or {}
    blue_synergy = 0.0
    red_synergy = 0.0
    notes: list[tuple[float, str]] = []

    for team_id, pair in relations.ally_pairs:
        if pair.games < 2:
            continue
        wr = shrunk_winrate(pair.wins, max(0, pair.games - pair.wins), prior_games=6.0)
        contrib = (wr - 0.5) * 1.2 + 0.015
        if team_id == 100:
            blue_synergy += contrib
        elif team_id == 200:
            red_synergy += contrib
        pa = names.get(pair.puuid_a, "Ally")
        pb = names.get(pair.puuid_b, "Ally")
        side = "Blue" if team_id == 100 else "Red"
        notes.append(
            (abs(contrib) + 0.05, f"{side} duo {pa} + {pb} ({pair.wins}-{pair.games - pair.wins} together)")
        )

    ally_delta = _clamp(blue_synergy, -0.18, 0.18) - _clamp(red_synergy, -0.18, 0.18)

    enemy_edge = 0.0
    for pair in relations.enemy_pairs:
        if pair.games < 2:
            continue
        wr = shrunk_winrate(pair.wins, max(0, pair.games - pair.wins), prior_games=6.0)
        contrib = (wr - 0.5) * 1.0
        enemy_edge += contrib
        if abs(contrib) >= 0.05:
            pa = names.get(pair.puuid_a, "Blue")
            pb = names.get(pair.puuid_b, "Red")
            notes.append(
                (abs(contrib), f"Rematch: {pa} is {pair.wins}-{pair.games - pair.wins} vs {pb}")
            )

    net = ally_delta + _clamp(enemy_edge, -0.12, 0.12)
    ranked_notes = sorted(notes, key=lambda item: item[0], reverse=True)
    return _clamp(net, -0.25, 0.25), tuple(note for _, note in ranked_notes[:2])


def _classify_matchup(tracked: list[TrackedPlayerPrediction]) -> MatchupType:
    if len(tracked) <= 1:
        return "solo"
    teams = {item.team_id for item in tracked}
    return "same_team" if len(teams) == 1 else "head_to_head"


def _analyze_participant(
    participant: LiveParticipant,
    *,
    queue_id: int,
    tracked_puuid_to_label: dict[str, str],
    league_map: dict[str, list[LeagueEntry]],
    mastery_map: dict[str, ChampionMastery],
    recent_map: dict[str, RecentStats],
    champion_profile: ChampionProfile,
    inferred_role: str | None,
    lobby_median_mmr: float,
    weights: ModelWeights,
) -> PlayerAnalysis:
    puuid = participant.puuid
    is_tracked = bool(puuid and puuid in tracked_puuid_to_label)
    tracked_label = tracked_puuid_to_label.get(puuid) if puuid else None

    entries = league_map.get(puuid, []) if puuid else []
    entry = select_league_entry(entries, queue_id)

    if entry is not None:
        mmr_score = league_entry_to_mmr(entry)
        mmr_imputed = False
        season_wr = shrunk_winrate(
            entry.wins, entry.losses, weights.season_prior_games
        )
    else:
        mmr_score = lobby_median_mmr
        mmr_imputed = True
        season_wr = 0.5

    mastery = (
        mastery_map.get(puuid, ChampionMastery(champion_id=participant.champion_id))
        if puuid
        else ChampionMastery(champion_id=participant.champion_id)
    )
    recent = recent_map.get(puuid, RecentStats()) if puuid else RecentStats()

    main_role = recent.main_role
    on_main_role: bool | None = None
    if inferred_role is not None and main_role is not None:
        on_main_role = inferred_role == main_role

    m_score = mastery_to_score(
        mastery,
        recent,
        weights.champ_prior_games,
        profile=champion_profile,
        on_main_role=on_main_role,
    )
    f_score = recent_to_form_score(recent, entry, weights.recent_prior_games)

    player_rating = (
        ((mmr_score - lobby_median_mmr) / 400.0)
        + ((season_wr - 0.5) * 4.0)
        + (m_score - 0.35)
        + (f_score * 3.0)
    )

    return PlayerAnalysis(
        participant=participant,
        is_tracked=is_tracked,
        tracked_label=tracked_label,
        league_entry=entry,
        mastery=mastery,
        recent=recent,
        mmr_score=mmr_score,
        mmr_imputed=mmr_imputed,
        season_winrate_shrunk=season_wr,
        mastery_score=m_score,
        form_score=f_score,
        inferred_role=inferred_role,
        on_main_role=on_main_role,
        champion_profile=champion_profile,
        player_rating=player_rating,
    )


def predict_game(
    game: LiveGame,
    tracked_puuid_to_label: dict[str, str],
    league_map: dict[str, list[LeagueEntry]],
    mastery_map: dict[str, ChampionMastery],
    recent_map: dict[str, RecentStats],
    weights: ModelWeights = DEFAULT_WEIGHTS,
    *,
    champion_profiles: dict[int, ChampionProfile] | None = None,
    lobby_relations: LobbyRelations | None = None,
    empirical_champ_stats: EmpiricalChampionStats | None = None,
) -> PredictionResult:
    """Predict team and tracked-player win probabilities for a live game."""
    known_mmrs: list[float] = []
    for p in game.participants:
        if not p.puuid:
            continue
        entry = select_league_entry(league_map.get(p.puuid, []), game.queue_id)
        if entry is not None:
            known_mmrs.append(league_entry_to_mmr(entry))

    lobby_median_mmr = float(median(known_mmrs)) if known_mmrs else DEFAULT_IMPUTED_MMR

    resolved_profiles = {
        p.champion_id: resolve_champion_profile(
            p.champion_id, p.champion_name, champion_profiles
        )
        for p in game.participants
    }

    blue_raw = [p for p in game.participants if p.team_id == 100]
    red_raw = [p for p in game.participants if p.team_id == 200]
    blue_roles = infer_team_roles(blue_raw, resolved_profiles, recent_map, game.map_id)
    red_roles = infer_team_roles(red_raw, resolved_profiles, recent_map, game.map_id)
    role_by_key = {**blue_roles, **red_roles}

    analyses = [
        _analyze_participant(
            p,
            queue_id=game.queue_id,
            tracked_puuid_to_label=tracked_puuid_to_label,
            league_map=league_map,
            mastery_map=mastery_map,
            recent_map=recent_map,
            champion_profile=resolved_profiles[p.champion_id],
            inferred_role=role_by_key.get(p.puuid or p.riot_id),
            lobby_median_mmr=lobby_median_mmr,
            weights=weights,
        )
        for p in game.participants
    ]

    blue_players = tuple(a for a in analyses if a.participant.team_id == 100)
    red_players = tuple(a for a in analyses if a.participant.team_id == 200)

    if not blue_players or not red_players:
        tracked_preds = _build_tracked_predictions(analyses, blue_prob=0.5, red_prob=0.5)
        return PredictionResult(
            game=game,
            matchup_type=_classify_matchup(tracked_preds),
            tracked_predictions=tuple(tracked_preds),
            blue_win_prob=0.5,
            red_win_prob=0.5,
            predicted_winner_team=100,
            confidence=0.0,
            confidence_label="Low",
            supported_mode=False,
            blue_players=blue_players,
            red_players=red_players,
            factors=(),
            blue_comp=None,
            red_comp=None,
            draft_notes=(),
        )

    blue_profiles = tuple(
        a.champion_profile or resolved_profiles[a.participant.champion_id]
        for a in blue_players
    )
    red_profiles = tuple(
        a.champion_profile or resolved_profiles[a.participant.champion_id]
        for a in red_players
    )
    blue_comp = evaluate_team_composition(blue_profiles)
    red_comp = evaluate_team_composition(red_profiles)

    matchup_score, matchup_notes = evaluate_draft_matchup(
        blue_comp,
        red_comp,
        blue_profiles,
        red_profiles,
        empirical=empirical_champ_stats,
    )

    riot_id_by_puuid = {
        a.participant.puuid: (a.tracked_label or a.participant.riot_id)
        for a in analyses
        if a.participant.puuid
    }
    relation_score, relation_notes = evaluate_lobby_relations(
        lobby_relations, riot_id_by_puuid
    )

    avg_mmr_b = sum(a.mmr_score for a in blue_players) / len(blue_players)
    avg_mmr_r = sum(a.mmr_score for a in red_players) / len(red_players)

    avg_wr_b = sum(a.season_winrate_shrunk for a in blue_players) / len(blue_players)
    avg_wr_r = sum(a.season_winrate_shrunk for a in red_players) / len(red_players)

    avg_mast_b = sum(a.mastery_score for a in blue_players) / len(blue_players)
    avg_mast_r = sum(a.mastery_score for a in red_players) / len(red_players)

    avg_form_b = sum(a.form_score for a in blue_players) / len(blue_players)
    avg_form_r = sum(a.form_score for a in red_players) / len(red_players)

    side_logit = weights.sr_blue_side_bias if game.map_id == 11 else 0.0
    mmr_logit = weights.w_mmr * ((avg_mmr_b - avg_mmr_r) / 400.0)
    wr_logit = weights.w_season_wr * ((avg_wr_b - avg_wr_r) * 10.0)
    mastery_role_logit = weights.w_mastery_role * (avg_mast_b - avg_mast_r)
    form_synergy_logit = weights.w_form_synergy * (
        (avg_form_b - avg_form_r) * 5.0 + relation_score
    )
    team_comp_logit = weights.w_team_comp * (blue_comp.comp_score - red_comp.comp_score)
    champ_matchup_logit = weights.w_champ_matchup * matchup_score

    z = (
        side_logit
        + mmr_logit
        + wr_logit
        + mastery_role_logit
        + form_synergy_logit
        + team_comp_logit
        + champ_matchup_logit
    )
    raw_prob = _sigmoid(z)
    blue_win_prob = _clamp(raw_prob, weights.min_prob, weights.max_prob)
    red_win_prob = 1.0 - blue_win_prob
    predicted_winner_team = 100 if blue_win_prob >= 0.5 else 200

    net_prob_shift = blue_win_prob - 0.5

    def _prob_impact(logit_part: float) -> float:
        if abs(z) < 1e-9:
            return 0.0
        return (logit_part / z) * net_prob_shift

    comp_diff = blue_comp.comp_score - red_comp.comp_score
    form_delta_pts = (avg_form_b - avg_form_r) * 100

    factors = (
        FactorContribution(
            name="Players — Rank / MMR",
            blue_value=avg_mmr_b,
            red_value=avg_mmr_r,
            logit_delta=mmr_logit,
            prob_impact=_prob_impact(mmr_logit),
            summary=f"{avg_mmr_b - avg_mmr_r:+.0f} LP equiv",
        ),
        FactorContribution(
            name="Players — Season Winrate",
            blue_value=avg_wr_b,
            red_value=avg_wr_r,
            logit_delta=wr_logit,
            prob_impact=_prob_impact(wr_logit),
            summary=f"{(avg_wr_b - avg_wr_r) * 100:+.1f}% avg",
        ),
        FactorContribution(
            name="Champ Mastery & Role",
            blue_value=avg_mast_b,
            red_value=avg_mast_r,
            logit_delta=mastery_role_logit,
            prob_impact=_prob_impact(mastery_role_logit),
            summary=f"{avg_mast_b - avg_mast_r:+.2f} idx",
        ),
        FactorContribution(
            name="Recent Form & Synergy",
            blue_value=avg_form_b,
            red_value=avg_form_r,
            logit_delta=form_synergy_logit,
            prob_impact=_prob_impact(form_synergy_logit),
            summary=(
                f"{form_delta_pts:+.1f} pts"
                + (f" · rel {relation_score:+.2f}" if abs(relation_score) >= 0.02 else "")
            ),
        ),
        FactorContribution(
            name="Team Composition",
            blue_value=blue_comp.comp_score,
            red_value=red_comp.comp_score,
            logit_delta=team_comp_logit,
            prob_impact=_prob_impact(team_comp_logit),
            summary=f"{comp_diff:+.2f} comp idx",
        ),
        FactorContribution(
            name="Champion Matchups",
            blue_value=matchup_score,
            red_value=-matchup_score,
            logit_delta=champ_matchup_logit,
            prob_impact=_prob_impact(champ_matchup_logit),
            summary=f"{matchup_score:+.2f} draft edge",
        ),
        FactorContribution(
            name="Side Advantage",
            blue_value=1.0 if game.map_id == 11 else 0.0,
            red_value=0.0,
            logit_delta=side_logit,
            prob_impact=_prob_impact(side_logit),
            summary="Blue SR side" if side_logit > 0 else "Neutral map",
        ),
    )

    autofill_notes: list[str] = []
    for a in analyses:
        if a.on_main_role is False and a.inferred_role:
            side = "Blue" if a.participant.team_id == 100 else "Red"
            name = a.tracked_label or a.participant.riot_id
            autofill_notes.append(
                f"{side} {name} off-role ({a.inferred_role} vs {a.recent.main_role})"
            )

    comp_notes: list[str] = []
    if blue_comp.labels:
        comp_notes.append(f"Blue comp: {', '.join(blue_comp.labels)}")
    if red_comp.labels:
        comp_notes.append(f"Red comp: {', '.join(red_comp.labels)}")

    combined_notes: list[str] = []
    for note in (*matchup_notes, *relation_notes, *autofill_notes, *comp_notes):
        if note not in combined_notes:
            combined_notes.append(note)
        if len(combined_notes) >= 4:
            break

    total_players = len(blue_players) + len(red_players)
    ranked_cov = (
        sum(1 for a in (*blue_players, *red_players) if not a.mmr_imputed) / total_players
    )
    mastery_cov = (
        sum(1 for a in (*blue_players, *red_players) if a.mastery.champion_points > 0)
        / total_players
    )
    recent_cov = (
        sum(1 for a in (*blue_players, *red_players) if a.recent.games > 0)
        / total_players
    )
    confidence = 0.50 * ranked_cov + 0.25 * mastery_cov + 0.25 * recent_cov
    if confidence >= 0.80:
        confidence_label = "High"
    elif confidence >= 0.50:
        confidence_label = "Medium"
    else:
        confidence_label = "Low"

    tracked_preds = _build_tracked_predictions(
        (*blue_players, *red_players), blue_prob=blue_win_prob, red_prob=red_win_prob
    )

    return PredictionResult(
        game=game,
        matchup_type=_classify_matchup(tracked_preds),
        tracked_predictions=tuple(tracked_preds),
        blue_win_prob=blue_win_prob,
        red_win_prob=red_win_prob,
        predicted_winner_team=predicted_winner_team,
        confidence=confidence,
        confidence_label=confidence_label,
        supported_mode=True,
        blue_players=blue_players,
        red_players=red_players,
        factors=factors,
        blue_comp=blue_comp,
        red_comp=red_comp,
        draft_notes=tuple(combined_notes),
    )


def _build_tracked_predictions(
    analyses: list[PlayerAnalysis] | tuple[PlayerAnalysis, ...],
    *,
    blue_prob: float,
    red_prob: float,
) -> list[TrackedPlayerPrediction]:
    tracked: list[TrackedPlayerPrediction] = []
    for a in analyses:
        if not a.is_tracked or not a.participant.puuid:
            continue
        team_prob = blue_prob if a.participant.team_id == 100 else red_prob
        entry = a.league_entry
        tracked.append(
            TrackedPlayerPrediction(
                riot_id=a.tracked_label or a.participant.riot_id,
                puuid=a.participant.puuid,
                team_id=a.participant.team_id,
                champion_id=a.participant.champion_id,
                champion_name=a.participant.champion_name,
                win_prob=team_prob,
                display_rank=entry.display_rank if entry else "Unranked",
                season_winrate=entry.winrate if entry else None,
                season_games=entry.games if entry else 0,
            )
        )
    return tracked
