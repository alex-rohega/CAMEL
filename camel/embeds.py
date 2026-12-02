"""Discord embed builders for CAMEL notifications and slash commands."""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import discord

from camel.models import (
    AccuracyStats,
    LiveGame,
    MatchOutcome,
    PlayerAnalysis,
    PredictionResult,
    StoredPredictionRecord,
)

COLOR_BLUE = discord.Color.from_rgb(59, 130, 246)
COLOR_RED = discord.Color.from_rgb(239, 68, 68)
COLOR_GOLD = discord.Color.from_rgb(234, 179, 8)
COLOR_GREEN = discord.Color.from_rgb(34, 197, 94)
COLOR_NEUTRAL = discord.Color.from_rgb(107, 114, 128)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)] + "…"


def format_prob_bar(blue_prob: float, length: int = 10) -> str:
    """Render a compact 10-square probability bar (🟦 vs 🟥)."""
    clamped = max(0.0, min(1.0, blue_prob))
    blue_blocks = max(0, min(length, round(clamped * length)))
    red_blocks = length - blue_blocks
    return ("🟦" * blue_blocks) + ("🟥" * red_blocks)


def _format_elapsed(game: LiveGame) -> str:
    if game.game_start_time_ms <= 0:
        return "Loading screen"
    mins, secs = divmod(max(0, game.game_length_sec), 60)
    return f"{mins:02d}:{secs:02d}"


def _format_mastery_short(points: int) -> str:
    if points <= 0:
        return "0 pts"
    if points >= 1_000_000:
        return f"{points / 1_000_000:.1f}M"
    if points >= 1_000:
        return f"{points / 1_000:.0f}k"
    return str(points)


ROLE_SHORT_LABELS: dict[str, str] = {
    "TOP": "TOP",
    "JUNGLE": "JGL",
    "MIDDLE": "MID",
    "BOTTOM": "ADC",
    "UTILITY": "SUP",
}


def _format_roster(players: tuple[PlayerAnalysis, ...]) -> str:
    if not players:
        return "_No participants_"
    lines: list[str] = []
    for a in players:
        name = a.tracked_label or a.participant.riot_id
        name_fmt = f"**{name}** ⭐" if a.is_tracked else name
        champ = a.participant.champion_name
        role_tag = ""
        if a.inferred_role:
            short_role = ROLE_SHORT_LABELS.get(a.inferred_role, a.inferred_role)
            fill_tag = " ⚠️Fill" if a.on_main_role is False else ""
            role_tag = f"[{short_role}{fill_tag}] "
        rank_str = a.league_entry.display_rank if a.league_entry else "Unranked"
        if a.league_entry and a.league_entry.games > 0:
            wr_str = f"{a.league_entry.winrate * 100:.0f}% WR"
        else:
            wr_str = "—"
        mast_str = _format_mastery_short(a.mastery.champion_points)
        recent_str = ""
        if a.recent.games > 0:
            streak_icon = ""
            if a.recent.streak >= 3:
                streak_icon = "🔥"
            elif a.recent.streak <= -3:
                streak_icon = "❄️"
            recent_str = f" | {a.recent.wins}-{a.recent.losses}{streak_icon}"
        lines.append(
            f"• {role_tag}{name_fmt} ({champ}) — {rank_str} | {wr_str} | {mast_str}{recent_str}"
        )
    return _truncate("\n".join(lines), 1024)


def _format_factors(prediction: PredictionResult) -> str:
    if not prediction.factors:
        return "Non-5v5 / neutral mode — no factor breakdown."

    tracked = prediction.tracked_predictions
    orient_to_team_200 = (
        prediction.matchup_type in ("solo", "same_team")
        and tracked
        and tracked[0].team_id == 200
    )

    lines: list[str] = []
    for factor in prediction.factors:
        impact = -factor.prob_impact if orient_to_team_200 else factor.prob_impact
        pct = impact * 100
        if prediction.matchup_type == "head_to_head":
            side = "Blue" if factor.prob_impact >= 0 else "Red"
            lines.append(
                f"• **{factor.name}**: `{pct:+.1f}%` ({side} edge · {factor.summary})"
            )
        else:
            lines.append(f"• **{factor.name}**: `{pct:+.1f}%` ({factor.summary})")
    return _truncate("\n".join(lines), 1024)


def build_live_prediction_embed(prediction: PredictionResult) -> discord.Embed:
    """Build the live-game Discord alert embed."""
    game = prediction.game
    tracked = prediction.tracked_predictions

    if prediction.matchup_type == "head_to_head" and len(tracked) >= 2:
        p1, p2 = tracked[0], tracked[1]
        title = f"🐪 CAMEL Head-to-Head — {p1.riot_id} vs {p2.riot_id}"
        color = COLOR_GOLD
        blue_p = next((t for t in tracked if t.team_id == 100), p1)
        red_p = next((t for t in tracked if t.team_id == 200), p2)
        description = (
            f"**{game.queue_name}** ({game.platform_id}) • `{_format_elapsed(game)}`\n"
            f"🟦 **{blue_p.riot_id}** ({blue_p.champion_name}): **{prediction.blue_win_prob * 100:.1f}%**\n"
            f"🟥 **{red_p.riot_id}** ({red_p.champion_name}): **{prediction.red_win_prob * 100:.1f}%**\n"
            f"{format_prob_bar(prediction.blue_win_prob)}"
        )
    elif prediction.matchup_type == "same_team" and len(tracked) >= 2:
        names = " & ".join(tp.riot_id for tp in tracked)
        team_prob = tracked[0].win_prob
        team_id = tracked[0].team_id
        team_emoji = "🟦 Blue Side" if team_id == 100 else "🟥 Red Side"
        title = f"🐪 CAMEL Duo Alert — {names}"
        color = COLOR_GREEN if team_prob >= 0.55 else (COLOR_RED if team_prob <= 0.45 else COLOR_BLUE)
        champs = ", ".join(f"{tp.riot_id} ({tp.champion_name})" for tp in tracked)
        description = (
            f"**{game.queue_name}** ({game.platform_id}) • `{_format_elapsed(game)}`\n"
            f"Teammates on {team_emoji}: {champs}\n"
            f"**Predicted Win Probability: {team_prob * 100:.1f}%**\n"
            f"🟦 Blue `{prediction.blue_win_prob * 100:.1f}%` {format_prob_bar(prediction.blue_win_prob)} `{prediction.red_win_prob * 100:.1f}%` Red 🟥"
        )
    elif tracked:
        tp = tracked[0]
        team_emoji = "🟦 Blue Side" if tp.team_id == 100 else "🟥 Red Side"
        title = f"🐪 CAMEL Live Prediction — {tp.riot_id} ({tp.champion_name})"
        color = COLOR_GREEN if tp.win_prob >= 0.55 else (COLOR_RED if tp.win_prob <= 0.45 else COLOR_BLUE)
        description = (
            f"**{game.queue_name}** ({game.platform_id}) • `{_format_elapsed(game)}` • {team_emoji}\n"
            f"**{tp.riot_id} Win Probability: {tp.win_prob * 100:.1f}%**\n"
            f"🟦 Blue `{prediction.blue_win_prob * 100:.1f}%` {format_prob_bar(prediction.blue_win_prob)} `{prediction.red_win_prob * 100:.1f}%` Red 🟥"
        )
    else:
        title = f"🐪 CAMEL Live Prediction — {game.queue_name}"
        color = COLOR_BLUE
        description = (
            f"**{game.queue_name}** ({game.platform_id}) • `{_format_elapsed(game)}`\n"
            f"🟦 Blue `{prediction.blue_win_prob * 100:.1f}%` {format_prob_bar(prediction.blue_win_prob)} `{prediction.red_win_prob * 100:.1f}%` Red 🟥"
        )

    embed = discord.Embed(
        title=_truncate(title, 256),
        description=_truncate(description, 4096),
        color=color,
    )

    if not prediction.supported_mode:
        embed.add_field(
            name="Mode Note",
            value="Non-standard team layout detected; defaulting to 50.0% / 50.0%.",
            inline=False,
        )
    else:
        embed.add_field(
            name="Key Prediction Factors",
            value=_format_factors(prediction),
            inline=False,
        )
        if prediction.draft_notes:
            insights = "\n".join(f"• {note}" for note in prediction.draft_notes[:4])
            embed.add_field(
                name="Draft & Matchup Insights",
                value=_truncate(insights, 1024),
                inline=False,
            )

    blue_mix = (
        f" • {prediction.blue_comp.ad_share * 100:.0f}% AD / {prediction.blue_comp.ap_share * 100:.0f}% AP"
        if prediction.blue_comp is not None
        else ""
    )
    red_mix = (
        f" • {prediction.red_comp.ad_share * 100:.0f}% AD / {prediction.red_comp.ap_share * 100:.0f}% AP"
        if prediction.red_comp is not None
        else ""
    )
    embed.add_field(
        name=f"🟦 Blue Team ({prediction.blue_win_prob * 100:.1f}%){blue_mix}",
        value=_format_roster(prediction.blue_players),
        inline=False,
    )
    embed.add_field(
        name=f"🟥 Red Team ({prediction.red_win_prob * 100:.1f}%){red_mix}",
        value=_format_roster(prediction.red_players),
        inline=False,
    )
    embed.set_footer(
        text=_truncate(
            f"Data Confidence: {prediction.confidence_label} ({prediction.confidence * 100:.0f}%) • Match {game.match_id}",
            2048,
        )
    )
    return embed


def build_post_game_embed(
    record: StoredPredictionRecord,
    outcome: MatchOutcome,
    stats: AccuracyStats,
) -> discord.Embed:
    """Build the post-game result and CAMEL accuracy follow-up embed."""
    mins, secs = divmod(max(0, outcome.game_duration_sec), 60)
    duration_str = f"{mins}m {secs:02d}s"

    if outcome.status == "REMAKE":
        title = f"⚪ Remake Detected — {record.queue_name}"
        color = COLOR_NEUTRAL
        summary = (
            f"Match `{record.game_id}` ended in **{duration_str}** (< 5 min remake).\n"
            "Excluded from CAMEL accuracy & Brier score."
        )
    else:
        hit = record.prediction_correct is True
        winner_label = "🟦 Blue Team" if outcome.winning_team_id == 100 else "🟥 Red Team"
        title = (
            f"{'✅ CAMEL Prediction Hit!' if hit else '❌ CAMEL Prediction Missed'} — {record.queue_name}"
        )
        color = COLOR_GREEN if hit else COLOR_RED
        pred_winner = "🟦 Blue" if record.predicted_winner_team == 100 else "🟥 Red"
        brier_str = (
            f"{record.brier_score:.3f}" if record.brier_score is not None else "N/A"
        )
        summary = (
            f"**Winner:** {winner_label} in **{duration_str}**\n"
            f"**Predicted:** {pred_winner} ({max(record.blue_win_prob, record.red_win_prob) * 100:.1f}%) • "
            f"**Brier Score:** `{brier_str}`"
        )

    embed = discord.Embed(
        title=_truncate(title, 256),
        description=_truncate(summary, 4096),
        color=color,
    )

    if outcome.player_results:
        lines = []
        prob_by_puuid = {
            str(tp.get("puuid", "")): float(tp.get("win_prob", 0.5))
            for tp in record.tracked_summary
        }
        for pr in outcome.player_results:
            if outcome.status == "REMAKE":
                badge = "⚪ REMAKE"
            else:
                badge = "🏆 WIN" if pr.win else "💀 LOSS"
            pred_pct = prob_by_puuid.get(pr.puuid, 0.5) * 100
            lines.append(
                f"• **{pr.riot_id}** ({pr.champion_name}) — {badge} `{pr.kda_str}` (pred `{pred_pct:.1f}%`)"
            )
        embed.add_field(
            name="Tracked Players",
            value=_truncate("\n".join(lines), 1024),
            inline=False,
        )

    if stats.resolved_count > 0 and stats.accuracy is not None:
        acc_str = (
            f"{stats.correct_count}/{stats.resolved_count} ({stats.accuracy * 100:.1f}%)"
        )
        brier_avg = (
            f"{stats.avg_brier_score:.3f}" if stats.avg_brier_score is not None else "N/A"
        )
        embed.add_field(
            name="CAMEL Season Record",
            value=f"Accuracy: **{acc_str}** • Avg Brier: `{brier_avg}`",
            inline=False,
        )

    embed.set_footer(text=f"Match {record.game_id}")
    return embed


def build_status_embed(statuses: Iterable[dict]) -> discord.Embed:
    """Build `/status` embed showing live state and rank for tracked players."""
    embed = discord.Embed(
        title="🐪 CAMEL Tracked Players Status",
        color=COLOR_BLUE,
    )
    rows = list(statuses)
    if not rows:
        embed.description = "No tracked players configured."
        return embed

    for item in rows:
        riot_id = item["riot_id"]
        in_game = bool(item.get("in_game", False))
        rank_str = item.get("rank", "Unranked")
        wr_str = item.get("winrate", "—")
        if in_game:
            queue = item.get("queue_name", "In Game")
            champ = item.get("champion_name", "Unknown")
            elapsed = item.get("elapsed", "Live")
            status_line = f"🟢 **In Game** — {queue} as **{champ}** (`{elapsed}`)"
        else:
            status_line = "⚪ Not currently in game"

        embed.add_field(
            name=riot_id,
            value=_truncate(f"{status_line}\nRank: {rank_str} ({wr_str})", 1024),
            inline=False,
        )
    return embed


def build_accuracy_embed(stats: AccuracyStats) -> discord.Embed:
    """Build `/accuracy` embed summarizing CAMEL calibration and per-player records."""
    embed = discord.Embed(
        title="🐪 CAMEL Prediction Accuracy",
        color=COLOR_GOLD,
    )

    if stats.resolved_count == 0 or stats.accuracy is None:
        embed.description = (
            f"No resolved predictions yet (`{stats.pending_count}` pending, "
            f"`{stats.remake_count}` remakes)."
        )
        return embed

    brier_str = (
        f"{stats.avg_brier_score:.3f}" if stats.avg_brier_score is not None else "N/A"
    )
    streak_label = (
        f"+{stats.current_streak} hits"
        if stats.current_streak > 0
        else (f"{abs(stats.current_streak)} misses" if stats.current_streak < 0 else "0")
    )

    embed.description = (
        f"**Record:** {stats.correct_count}W - {stats.resolved_count - stats.correct_count}L "
        f"(**{stats.accuracy * 100:.1f}%**)\n"
        f"**Avg Brier Score:** `{brier_str}` *(lower is better; 0.25 = coin flip)*\n"
        f"**Current Streak:** {streak_label} • **Pending:** {stats.pending_count} • **Remakes:** {stats.remake_count}"
    )

    if stats.per_player:
        lines = []
        for ps in stats.per_player:
            actual_wr = (ps.actual_wins / ps.games) * 100 if ps.games else 0.0
            camel_acc = (ps.camel_correct / ps.games) * 100 if ps.games else 0.0
            lines.append(
                f"• **{ps.riot_id}**: {ps.games} games | Player WR `{actual_wr:.1f}%` "
                f"(avg pred `{ps.avg_predicted_win_prob * 100:.1f}%`) | CAMEL `{camel_acc:.1f}%`"
            )
        embed.add_field(
            name="Per-Player Breakdown",
            value=_truncate("\n".join(lines), 1024),
            inline=False,
        )
    return embed


def build_history_embed(records: list[StoredPredictionRecord]) -> discord.Embed:
    """Build `/history` embed listing recent predictions."""
    embed = discord.Embed(
        title="🐪 Recent CAMEL Predictions",
        color=COLOR_BLUE,
    )
    if not records:
        embed.description = "No predictions recorded yet."
        return embed

    lines: list[str] = []
    for rec in records:
        if rec.status == "PENDING":
            icon = "⏳"
        elif rec.status == "REMAKE":
            icon = "⚪"
        elif rec.status == "EXPIRED":
            icon = "⌛"
        elif rec.prediction_correct:
            icon = "✅"
        else:
            icon = "❌"

        players_str = " & ".join(
            f"{tp.get('riot_id')} ({tp.get('champion_name')}: {float(tp.get('win_prob', 0.5)) * 100:.0f}%)"
            for tp in rec.tracked_summary
        )
        try:
            ts = int(datetime.fromisoformat(rec.created_at).timestamp())
            when = f"<t:{ts}:R>"
        except ValueError:
            when = rec.created_at
        lines.append(f"{icon} **{rec.queue_name}** — {players_str} • {when}")

    embed.description = _truncate("\n".join(lines), 4096)
    return embed
