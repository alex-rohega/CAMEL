"""Typed data models for CAMEL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

APEX_TIERS = {"MASTER", "GRANDMASTER", "CHALLENGER"}
VALID_ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")


@dataclass(frozen=True)
class RiotAccount:
    """Resolved Riot account identity."""

    puuid: str
    game_name: str
    tag_line: str

    @property
    def riot_id(self) -> str:
        return f"{self.game_name}#{self.tag_line}"


@dataclass(frozen=True)
class LeagueEntry:
    """Ranked league entry from League-V4."""

    queue_type: str
    tier: str
    rank: str
    league_points: int
    wins: int
    losses: int
    hot_streak: bool = False
    veteran: bool = False
    fresh_blood: bool = False

    @property
    def games(self) -> int:
        return self.wins + self.losses

    @property
    def winrate(self) -> float:
        total = self.games
        return (self.wins / total) if total > 0 else 0.5

    @property
    def display_rank(self) -> str:
        tier_upper = self.tier.upper()
        tier_title = tier_upper.title()
        if tier_upper in APEX_TIERS:
            return f"{tier_title} {self.league_points} LP"
        if self.rank:
            return f"{tier_title} {self.rank} {self.league_points} LP"
        return f"{tier_title} {self.league_points} LP"


@dataclass(frozen=True)
class ChampionMastery:
    """Champion mastery summary for a participant on their current champion."""

    champion_id: int
    champion_level: int = 0
    champion_points: int = 0


@dataclass(frozen=True)
class RecentStats:
    """Recent match performance aggregated from Match-V5."""

    games: int = 0
    wins: int = 0
    losses: int = 0
    avg_kda: float = 2.0
    streak: int = 0  # positive = win streak, negative = loss streak
    champ_games: int = 0
    champ_wins: int = 0
    role_counts: tuple[tuple[str, int], ...] = ()

    @property
    def winrate(self) -> float:
        return (self.wins / self.games) if self.games > 0 else 0.5

    @property
    def main_role(self) -> str | None:
        valid = [
            (role, count)
            for role, count in self.role_counts
            if role in VALID_ROLES and count > 0
        ]
        if not valid:
            return None
        total = sum(count for _, count in valid)
        top_role, top_count = max(valid, key=lambda item: (item[1], item[0]))
        if top_count >= 2 and (top_count / total) >= 0.5:
            return top_role
        return None


@dataclass(frozen=True)
class ChampionProfile:
    """Normalized tactical and statistical profile for a League champion."""

    champion_id: int
    name: str
    tags: tuple[str, ...]
    physical_damage: float
    magic_damage: float
    durability: float
    engage_cc: float
    peel_disengage: float
    burst_dive: float
    tank_shred: float
    range_poke: float
    anti_ad: float
    anti_ap: float
    difficulty: float
    is_ranged: bool
    likely_roles: tuple[str, ...] = ()


@dataclass(frozen=True)
class TeamCompSummary:
    """Team-wide champion composition traits and internal synergy score."""

    ad_share: float
    ap_share: float
    frontline_count: int
    squishy_count: int
    ranged_count: int
    avg_durability: float
    engage_score: float
    peel_score: float
    dive_score: float
    shred_score: float
    poke_score: float
    max_anti_ad: float
    max_anti_ap: float
    comp_score: float
    labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlayerPairHistory:
    """Observed shared-match history between two players in the live lobby."""

    puuid_a: str
    puuid_b: str
    games: int
    wins: int  # for allies: wins together; for enemies: wins for puuid_a vs puuid_b


@dataclass(frozen=True)
class LobbyRelations:
    """Detected teammate duo synergy and cross-team player rematches."""

    ally_pairs: tuple[tuple[int, PlayerPairHistory], ...] = ()
    enemy_pairs: tuple[PlayerPairHistory, ...] = ()


@dataclass(frozen=True)
class EmpiricalChampionStats:
    """Patch-scoped observed champion and matchup counts from SQLite."""

    patch: str | None = None
    champ_records: dict[int, tuple[int, int]] = field(default_factory=dict)
    vs_records: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)
    with_records: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class LiveParticipant:
    """Participant in a live Spectator-V5 game."""

    puuid: str | None
    riot_id: str
    team_id: int
    champion_id: int
    champion_name: str
    spell1_id: int = 0
    spell2_id: int = 0


@dataclass(frozen=True)
class LobbyContext:
    """All participant, relation, and champion context gathered for a live lobby."""

    league_map: dict[str, list[LeagueEntry]]
    mastery_map: dict[str, ChampionMastery]
    recent_map: dict[str, RecentStats]
    relations: LobbyRelations = field(default_factory=LobbyRelations)
    champion_profiles: dict[int, ChampionProfile] = field(default_factory=dict)
    fetched_matches: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class LiveGame:
    """Active Spectator-V5 game snapshot."""

    numeric_game_id: int
    platform_id: str
    game_mode: str
    game_type: str
    queue_id: int
    queue_name: str
    map_id: int
    game_start_time_ms: int
    game_length_sec: int
    participants: tuple[LiveParticipant, ...]

    @property
    def match_id(self) -> str:
        return f"{self.platform_id.upper()}_{self.numeric_game_id}"


@dataclass(frozen=True)
class PlayerAnalysis:
    """Computed feature values for a single participant in a live game."""

    participant: LiveParticipant
    is_tracked: bool
    tracked_label: str | None
    league_entry: LeagueEntry | None
    mastery: ChampionMastery
    recent: RecentStats
    mmr_score: float
    mmr_imputed: bool
    season_winrate_shrunk: float
    mastery_score: float
    form_score: float
    inferred_role: str | None = None
    on_main_role: bool | None = None
    champion_profile: ChampionProfile | None = None
    player_rating: float = 0.0


@dataclass(frozen=True)
class FactorContribution:
    """Single interpretable factor contributing to the logistic prediction."""

    name: str
    blue_value: float
    red_value: float
    logit_delta: float
    prob_impact: float
    summary: str


@dataclass(frozen=True)
class TrackedPlayerPrediction:
    """Prediction summary from the viewpoint of a tracked player."""

    riot_id: str
    puuid: str
    team_id: int
    champion_id: int
    champion_name: str
    win_prob: float
    display_rank: str
    season_winrate: float | None
    season_games: int


MatchupType = Literal["solo", "same_team", "head_to_head"]


@dataclass(frozen=True)
class PredictionResult:
    """Complete live-game win probability prediction."""

    game: LiveGame
    matchup_type: MatchupType
    tracked_predictions: tuple[TrackedPlayerPrediction, ...]
    blue_win_prob: float
    red_win_prob: float
    predicted_winner_team: int
    confidence: float
    confidence_label: str
    supported_mode: bool
    blue_players: tuple[PlayerAnalysis, ...]
    red_players: tuple[PlayerAnalysis, ...]
    factors: tuple[FactorContribution, ...]
    blue_comp: TeamCompSummary | None = None
    red_comp: TeamCompSummary | None = None
    draft_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlayerMatchResult:
    """Post-game outcome summary for one tracked player."""

    riot_id: str
    puuid: str
    team_id: int
    champion_name: str
    win: bool
    kills: int
    deaths: int
    assists: int

    @property
    def kda_str(self) -> str:
        return f"{self.kills}/{self.deaths}/{self.assists}"


@dataclass(frozen=True)
class MatchOutcome:
    """Resolved outcome for a tracked match from Match-V5."""

    game_id: str
    status: Literal["RESOLVED", "REMAKE"]
    winning_team_id: int | None
    game_duration_sec: int
    player_results: tuple[PlayerMatchResult, ...] = ()


@dataclass(frozen=True)
class TrackedPlayerStats:
    """Aggregated prediction performance for one tracked Riot ID."""

    riot_id: str
    games: int
    actual_wins: int
    avg_predicted_win_prob: float
    camel_correct: int


@dataclass(frozen=True)
class AccuracyStats:
    """Overall CAMEL prediction accuracy and calibration metrics."""

    total_predictions: int
    pending_count: int
    resolved_count: int
    remake_count: int
    expired_count: int
    correct_count: int
    accuracy: float | None
    avg_brier_score: float | None
    current_streak: int  # positive = consecutive hits, negative = consecutive misses
    per_player: tuple[TrackedPlayerStats, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class StoredPredictionRecord:
    """Persisted prediction record returned from SQLite storage."""

    game_id: str
    numeric_game_id: int
    platform: str
    queue_id: int
    queue_name: str
    matchup_type: MatchupType
    tracked_summary: tuple[dict, ...]
    blue_win_prob: float
    red_win_prob: float
    predicted_winner_team: int
    confidence: float
    factors: tuple[dict, ...]
    channel_id: int | None
    message_id: int | None
    created_at: str
    status: str
    actual_winner_team: int | None
    game_duration_sec: int | None
    prediction_correct: bool | None
    brier_score: float | None
    resolved_at: str | None
