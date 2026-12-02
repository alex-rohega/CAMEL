"""SQLite persistence and accuracy analytics for CAMEL."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from camel.models import (
    AccuracyStats,
    EmpiricalChampionStats,
    MatchOutcome,
    PredictionResult,
    RiotAccount,
    StoredPredictionRecord,
    TrackedPlayerStats,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PredictionStore:
    """Thread-safe SQLite store for cached Riot accounts and prediction history."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            if str(self.db_path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account_cache (
                    riot_id_lower TEXT PRIMARY KEY,
                    game_name TEXT NOT NULL,
                    tag_line TEXT NOT NULL,
                    puuid TEXT NOT NULL,
                    platform TEXT NOT NULL,
                    api_key_hash TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                )
                """
            )
            acct_cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(account_cache)").fetchall()
            }
            if "api_key_hash" not in acct_cols:
                self._conn.execute(
                    "ALTER TABLE account_cache ADD COLUMN api_key_hash TEXT NOT NULL DEFAULT ''"
                )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    game_id TEXT PRIMARY KEY,
                    numeric_game_id INTEGER NOT NULL,
                    platform TEXT NOT NULL,
                    queue_id INTEGER NOT NULL,
                    queue_name TEXT NOT NULL,
                    matchup_type TEXT NOT NULL,
                    tracked_summary_json TEXT NOT NULL,
                    blue_win_prob REAL NOT NULL,
                    red_win_prob REAL NOT NULL,
                    predicted_winner_team INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    factors_json TEXT NOT NULL,
                    channel_id INTEGER,
                    message_id INTEGER,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    actual_winner_team INTEGER,
                    game_duration_sec INTEGER,
                    prediction_correct INTEGER,
                    brier_score REAL,
                    resolved_at TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_status ON predictions(status)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingested_matches (
                    match_id TEXT PRIMARY KEY,
                    patch TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS champion_stats (
                    patch TEXT NOT NULL,
                    champion_id INTEGER NOT NULL,
                    games INTEGER NOT NULL,
                    wins INTEGER NOT NULL,
                    PRIMARY KEY (patch, champion_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS champion_matchups (
                    patch TEXT NOT NULL,
                    champ_a INTEGER NOT NULL,
                    champ_b INTEGER NOT NULL,
                    relation TEXT NOT NULL,
                    games INTEGER NOT NULL,
                    a_wins INTEGER NOT NULL,
                    PRIMARY KEY (patch, champ_a, champ_b, relation)
                )
                """
            )

    def close(self) -> None:
        self._conn.close()

    def upsert_account(
        self, account: RiotAccount, platform: str, api_key_hash: str = ""
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO account_cache (
                    riot_id_lower, game_name, tag_line, puuid, platform, api_key_hash, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(riot_id_lower) DO UPDATE SET
                    game_name = excluded.game_name,
                    tag_line = excluded.tag_line,
                    puuid = excluded.puuid,
                    platform = excluded.platform,
                    api_key_hash = excluded.api_key_hash,
                    updated_at = excluded.updated_at
                """,
                (
                    account.riot_id.lower(),
                    account.game_name,
                    account.tag_line,
                    account.puuid,
                    platform.lower(),
                    api_key_hash,
                    utc_now_iso(),
                ),
            )

    def get_cached_account(
        self, riot_id: str, platform: str, api_key_hash: str = ""
    ) -> RiotAccount | None:
        row = self._conn.execute(
            """
            SELECT puuid, game_name, tag_line
            FROM account_cache
            WHERE riot_id_lower = ? AND platform = ? AND api_key_hash = ?
            """,
            (riot_id.strip().lower(), platform.lower(), api_key_hash),
        ).fetchone()
        if row is None:
            return None
        return RiotAccount(
            puuid=str(row["puuid"]),
            game_name=str(row["game_name"]),
            tag_line=str(row["tag_line"]),
        )

    def has_prediction(self, game_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM predictions WHERE game_id = ?", (game_id,)
        ).fetchone()
        return row is not None

    def save_prediction(
        self,
        prediction: PredictionResult,
        *,
        channel_id: int | None = None,
        message_id: int | None = None,
        created_at: str | None = None,
    ) -> StoredPredictionRecord:
        tracked_summary = [asdict(tp) for tp in prediction.tracked_predictions]
        factors_payload = [asdict(f) for f in prediction.factors]
        created = created_at or utc_now_iso()

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO predictions (
                    game_id, numeric_game_id, platform, queue_id, queue_name,
                    matchup_type, tracked_summary_json, blue_win_prob, red_win_prob,
                    predicted_winner_team, confidence, factors_json,
                    channel_id, message_id, created_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')
                """,
                (
                    prediction.game.match_id,
                    prediction.game.numeric_game_id,
                    prediction.game.platform_id.lower(),
                    prediction.game.queue_id,
                    prediction.game.queue_name,
                    prediction.matchup_type,
                    json.dumps(tracked_summary),
                    prediction.blue_win_prob,
                    prediction.red_win_prob,
                    prediction.predicted_winner_team,
                    prediction.confidence,
                    json.dumps(factors_payload),
                    channel_id,
                    message_id,
                    created,
                ),
            )
        record = self.get_prediction(prediction.game.match_id)
        assert record is not None
        return record

    def update_message_ref(
        self, game_id: str, *, channel_id: int, message_id: int
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE predictions
                SET channel_id = ?, message_id = ?
                WHERE game_id = ?
                """,
                (channel_id, message_id, game_id),
            )

    def get_prediction(self, game_id: str) -> StoredPredictionRecord | None:
        row = self._conn.execute(
            "SELECT * FROM predictions WHERE game_id = ?", (game_id,)
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_pending_predictions(self) -> list[StoredPredictionRecord]:
        rows = self._conn.execute(
            "SELECT * FROM predictions WHERE status = 'PENDING' ORDER BY created_at ASC"
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def resolve_prediction(
        self, outcome: MatchOutcome, *, resolved_at: str | None = None
    ) -> StoredPredictionRecord | None:
        existing = self.get_prediction(outcome.game_id)
        if existing is None:
            return None

        resolved_ts = resolved_at or utc_now_iso()
        if outcome.status == "REMAKE":
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE predictions
                    SET status = 'REMAKE',
                        actual_winner_team = NULL,
                        game_duration_sec = ?,
                        prediction_correct = NULL,
                        brier_score = NULL,
                        resolved_at = ?
                    WHERE game_id = ?
                    """,
                    (outcome.game_duration_sec, resolved_ts, outcome.game_id),
                )
        else:
            if outcome.winning_team_id not in (100, 200):
                raise ValueError(
                    f"Resolved match requires winning_team_id 100 or 200, got {outcome.winning_team_id}"
                )
            y_blue = 1.0 if outcome.winning_team_id == 100 else 0.0
            brier = (existing.blue_win_prob - y_blue) ** 2
            correct = (
                1 if existing.predicted_winner_team == outcome.winning_team_id else 0
            )
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE predictions
                    SET status = 'RESOLVED',
                        actual_winner_team = ?,
                        game_duration_sec = ?,
                        prediction_correct = ?,
                        brier_score = ?,
                        resolved_at = ?
                    WHERE game_id = ?
                    """,
                    (
                        outcome.winning_team_id,
                        outcome.game_duration_sec,
                        correct,
                        brier,
                        resolved_ts,
                        outcome.game_id,
                    ),
                )
        return self.get_prediction(outcome.game_id)

    def mark_expired(self, game_id: str, *, resolved_at: str | None = None) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE predictions
                SET status = 'EXPIRED', resolved_at = ?
                WHERE game_id = ? AND status = 'PENDING'
                """,
                (resolved_at or utc_now_iso(), game_id),
            )

    def get_recent_predictions(self, limit: int = 10) -> list[StoredPredictionRecord]:
        capped = max(1, min(50, limit))
        rows = self._conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?",
            (capped,),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_accuracy_stats(self) -> AccuracyStats:
        rows = self._conn.execute("SELECT * FROM predictions").fetchall()
        total = len(rows)
        pending = sum(1 for r in rows if r["status"] == "PENDING")
        resolved = [r for r in rows if r["status"] == "RESOLVED"]
        remakes = sum(1 for r in rows if r["status"] == "REMAKE")
        expired = sum(1 for r in rows if r["status"] == "EXPIRED")

        resolved_count = len(resolved)
        correct_count = sum(1 for r in resolved if r["prediction_correct"] == 1)
        accuracy = (correct_count / resolved_count) if resolved_count > 0 else None

        briers = [float(r["brier_score"]) for r in resolved if r["brier_score"] is not None]
        avg_brier = (sum(briers) / len(briers)) if briers else None

        ordered_resolved = self._conn.execute(
            """
            SELECT prediction_correct
            FROM predictions
            WHERE status = 'RESOLVED'
            ORDER BY COALESCE(resolved_at, created_at) DESC, created_at DESC
            """
        ).fetchall()
        streak = 0
        if ordered_resolved:
            first_hit = ordered_resolved[0]["prediction_correct"] == 1
            for row in ordered_resolved:
                is_hit = row["prediction_correct"] == 1
                if is_hit == first_hit:
                    streak += 1 if first_hit else -1
                else:
                    break

        per_player_acc: dict[str, dict[str, Any]] = {}
        for r in resolved:
            actual_team = r["actual_winner_team"]
            correct_flag = r["prediction_correct"] == 1
            for tp in json.loads(r["tracked_summary_json"]):
                riot_id = str(tp.get("riot_id", "Unknown"))
                bucket = per_player_acc.setdefault(
                    riot_id,
                    {
                        "games": 0,
                        "actual_wins": 0,
                        "prob_sum": 0.0,
                        "camel_correct": 0,
                    },
                )
                bucket["games"] += 1
                if actual_team is not None and int(tp.get("team_id", 0)) == actual_team:
                    bucket["actual_wins"] += 1
                bucket["prob_sum"] += float(tp.get("win_prob", 0.5))
                if correct_flag:
                    bucket["camel_correct"] += 1

        per_player = tuple(
            TrackedPlayerStats(
                riot_id=riot_id,
                games=data["games"],
                actual_wins=data["actual_wins"],
                avg_predicted_win_prob=data["prob_sum"] / data["games"],
                camel_correct=data["camel_correct"],
            )
            for riot_id, data in sorted(per_player_acc.items())
        )

        return AccuracyStats(
            total_predictions=total,
            pending_count=pending,
            resolved_count=resolved_count,
            remake_count=remakes,
            expired_count=expired,
            correct_count=correct_count,
            accuracy=accuracy,
            avg_brier_score=avg_brier,
            current_streak=streak,
            per_player=per_player,
        )

    @staticmethod
    def _extract_patch(game_version: str) -> str:
        parts = [part.strip() for part in str(game_version or "").split(".") if part.strip()]
        if len(parts) >= 2:
            return f"{parts[0]}.{parts[1]}"
        return parts[0] if parts else "unknown"

    def ingest_match_dtos(self, match_dtos: Iterable[dict[str, Any]]) -> int:
        """Persist champion winrate and WITH/VS matchup counts from Match-V5 DTOs."""
        ingested = 0
        now_iso = utc_now_iso()
        with self._conn:
            for dto in match_dtos:
                metadata = dto.get("metadata", {})
                info = dto.get("info", {})
                match_id = str(metadata.get("matchId") or info.get("gameId") or "").strip()
                if not match_id:
                    continue
                duration = int(info.get("gameDuration", 0) or 0)
                if duration < 300:
                    continue
                already = self._conn.execute(
                    "SELECT 1 FROM ingested_matches WHERE match_id = ?", (match_id,)
                ).fetchone()
                if already is not None:
                    continue

                participants = info.get("participants", [])
                team_100: list[tuple[int, bool]] = []
                team_200: list[tuple[int, bool]] = []
                for mp in participants:
                    cid = int(mp.get("championId", 0) or 0)
                    tid = int(mp.get("teamId", 0) or 0)
                    win = bool(mp.get("win", False))
                    if cid <= 0 or tid not in (100, 200):
                        continue
                    if tid == 100:
                        team_100.append((cid, win))
                    else:
                        team_200.append((cid, win))

                if not team_100 or not team_200:
                    continue

                patch = self._extract_patch(str(info.get("gameVersion", "")))
                self._conn.execute(
                    "INSERT INTO ingested_matches (match_id, patch, ingested_at) VALUES (?, ?, ?)",
                    (match_id, patch, now_iso),
                )

                for cid, win in (*team_100, *team_200):
                    self._conn.execute(
                        """
                        INSERT INTO champion_stats (patch, champion_id, games, wins)
                        VALUES (?, ?, 1, ?)
                        ON CONFLICT(patch, champion_id) DO UPDATE SET
                            games = games + 1,
                            wins = wins + excluded.wins
                        """,
                        (patch, cid, 1 if win else 0),
                    )

                for team_list in (team_100, team_200):
                    for idx, (ca, wa) in enumerate(team_list):
                        for cb, _ in team_list[idx + 1 :]:
                            low_id, high_id = (ca, cb) if ca <= cb else (cb, ca)
                            self._conn.execute(
                                """
                                INSERT INTO champion_matchups (
                                    patch, champ_a, champ_b, relation, games, a_wins
                                ) VALUES (?, ?, ?, 'WITH', 1, ?)
                                ON CONFLICT(patch, champ_a, champ_b, relation) DO UPDATE SET
                                    games = games + 1,
                                    a_wins = a_wins + excluded.a_wins
                                """,
                                (patch, low_id, high_id, 1 if wa else 0),
                            )

                for ca, wa in team_100:
                    for cb, wb in team_200:
                        self._conn.execute(
                            """
                            INSERT INTO champion_matchups (
                                patch, champ_a, champ_b, relation, games, a_wins
                            ) VALUES (?, ?, ?, 'VS', 1, ?)
                            ON CONFLICT(patch, champ_a, champ_b, relation) DO UPDATE SET
                                games = games + 1,
                                a_wins = a_wins + excluded.a_wins
                            """,
                            (patch, ca, cb, 1 if wa else 0),
                        )
                        self._conn.execute(
                            """
                            INSERT INTO champion_matchups (
                                patch, champ_a, champ_b, relation, games, a_wins
                            ) VALUES (?, ?, ?, 'VS', 1, ?)
                            ON CONFLICT(patch, champ_a, champ_b, relation) DO UPDATE SET
                                games = games + 1,
                                a_wins = a_wins + excluded.a_wins
                            """,
                            (patch, cb, ca, 1 if wb else 0),
                        )

                ingested += 1
        return ingested

    def get_empirical_champion_stats(
        self, champion_ids: Iterable[int], patch: str | None = None
    ) -> EmpiricalChampionStats:
        """Fetch observed champion winrates and WITH/VS matchup records for a patch."""
        unique_ids = sorted({int(cid) for cid in champion_ids if int(cid) > 0})
        if not unique_ids:
            return EmpiricalChampionStats(patch=patch)

        resolved_patch = patch
        if resolved_patch is None:
            row = self._conn.execute(
                "SELECT patch FROM ingested_matches ORDER BY ingested_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return EmpiricalChampionStats(patch=None)
            resolved_patch = str(row["patch"])

        placeholders = ",".join("?" for _ in unique_ids)
        champ_rows = self._conn.execute(
            f"""
            SELECT champion_id, games, wins
            FROM champion_stats
            WHERE patch = ? AND champion_id IN ({placeholders})
            """,
            (resolved_patch, *unique_ids),
        ).fetchall()
        champ_records = {
            int(r["champion_id"]): (int(r["games"]), int(r["wins"]))
            for r in champ_rows
        }

        matchup_rows = self._conn.execute(
            f"""
            SELECT champ_a, champ_b, relation, games, a_wins
            FROM champion_matchups
            WHERE patch = ?
              AND champ_a IN ({placeholders})
              AND champ_b IN ({placeholders})
            """,
            (resolved_patch, *unique_ids, *unique_ids),
        ).fetchall()

        vs_records: dict[tuple[int, int], tuple[int, int]] = {}
        with_records: dict[tuple[int, int], tuple[int, int]] = {}
        for r in matchup_rows:
            pair = (int(r["champ_a"]), int(r["champ_b"]))
            val = (int(r["games"]), int(r["a_wins"]))
            if r["relation"] == "VS":
                vs_records[pair] = val
            elif r["relation"] == "WITH":
                with_records[pair] = val

        return EmpiricalChampionStats(
            patch=resolved_patch,
            champ_records=champ_records,
            vs_records=vs_records,
            with_records=with_records,
        )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> StoredPredictionRecord:
        pred_correct = row["prediction_correct"]
        return StoredPredictionRecord(
            game_id=str(row["game_id"]),
            numeric_game_id=int(row["numeric_game_id"]),
            platform=str(row["platform"]),
            queue_id=int(row["queue_id"]),
            queue_name=str(row["queue_name"]),
            matchup_type=row["matchup_type"],
            tracked_summary=tuple(json.loads(row["tracked_summary_json"])),
            blue_win_prob=float(row["blue_win_prob"]),
            red_win_prob=float(row["red_win_prob"]),
            predicted_winner_team=int(row["predicted_winner_team"]),
            confidence=float(row["confidence"]),
            factors=tuple(json.loads(row["factors_json"])),
            channel_id=row["channel_id"],
            message_id=row["message_id"],
            created_at=str(row["created_at"]),
            status=str(row["status"]),
            actual_winner_team=row["actual_winner_team"],
            game_duration_sec=row["game_duration_sec"],
            prediction_correct=None if pred_correct is None else bool(pred_correct),
            brier_score=row["brier_score"],
            resolved_at=row["resolved_at"],
        )
