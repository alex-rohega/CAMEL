"""Live game polling, prediction orchestration, and post-game resolution."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable

from camel.config import Config, parse_riot_id
from camel.models import (
    AccuracyStats,
    LiveGame,
    MatchOutcome,
    PlayerMatchResult,
    PredictionResult,
    RiotAccount,
    StoredPredictionRecord,
)
from camel.predictor import predict_game, select_league_entry
from camel.riot_client import RiotAPIError, RiotAuthError, RiotClient
from camel.storage import PredictionStore

logger = logging.getLogger(__name__)

OnPredictionCallback = Callable[[PredictionResult], Awaitable[tuple[int, int] | None]]
OnOutcomeCallback = Callable[
    [StoredPredictionRecord, MatchOutcome, AccuracyStats], Awaitable[None]
]
OnAuthErrorCallback = Callable[[RiotAuthError], Awaitable[None]]


class GameMonitor:
    """Polls Spectator-V5 for tracked players and resolves finished Match-V5 games."""

    def __init__(
        self,
        config: Config,
        riot_client: RiotClient,
        store: PredictionStore,
        *,
        on_prediction: OnPredictionCallback | None = None,
        on_outcome: OnOutcomeCallback | None = None,
        on_auth_error: OnAuthErrorCallback | None = None,
    ) -> None:
        self.config = config
        self.riot_client = riot_client
        self.store = store
        self.on_prediction = on_prediction
        self.on_outcome = on_outcome
        self.on_auth_error = on_auth_error

        self.tracked_accounts: dict[str, RiotAccount] = {}  # puuid -> RiotAccount
        self._active_match_ids: set[str] = set()
        self._auth_error_notified = False
        self._api_key_hash = hashlib.sha256(
            config.riot_api_key.encode("utf-8")
        ).hexdigest()[:16]

    @property
    def tracked_puuid_to_label(self) -> dict[str, str]:
        return {puuid: acc.riot_id for puuid, acc in self.tracked_accounts.items()}

    async def resolve_tracked_players(self) -> dict[str, RiotAccount]:
        """Resolve configured Riot IDs via SQLite cache or Riot Account-V1."""
        resolved: dict[str, RiotAccount] = {}
        for player_cfg in self.config.tracked_players:
            cached = self.store.get_cached_account(
                player_cfg.riot_id,
                self.config.riot_platform,
                api_key_hash=self._api_key_hash,
            )
            if cached is not None:
                resolved[cached.puuid] = cached
                continue
            account = await self.riot_client.get_account_by_riot_id(
                player_cfg.game_name, player_cfg.tag_line
            )
            self.store.upsert_account(
                account,
                self.config.riot_platform,
                api_key_hash=self._api_key_hash,
            )
            resolved[account.puuid] = account
            logger.info("Resolved %s -> %s", account.riot_id, account.puuid)

        self.tracked_accounts = resolved
        return resolved

    async def poll_once(self) -> tuple[list[PredictionResult], list[StoredPredictionRecord]]:
        """Run one poll cycle: detect new live games and resolve finished ones."""
        try:
            if not self.tracked_accounts:
                await self.resolve_tracked_players()
            new_predictions = await self.check_live_games()
            resolved_records = await self.resolve_finished_games()
            if self._auth_error_notified:
                self._auth_error_notified = False
                logger.info("Riot API key authentication recovered.")
            return new_predictions, resolved_records
        except RiotAuthError as exc:
            logger.error("Riot API authentication failed: %s", exc)
            if not self._auth_error_notified:
                self._auth_error_notified = True
                if self.on_auth_error is not None:
                    await self.on_auth_error(exc)
            return [], []

    async def check_live_games(self) -> list[PredictionResult]:
        """Check Spectator-V5 for tracked players and emit predictions for new games."""
        if not self.tracked_accounts:
            await self.resolve_tracked_players()

        seen_puuids: set[str] = set()
        active_match_ids: set[str] = set()
        new_predictions: list[PredictionResult] = []
        tracked_map = self.tracked_puuid_to_label

        for puuid, account in self.tracked_accounts.items():
            if puuid in seen_puuids:
                continue
            try:
                live_game = await self.riot_client.get_active_game(puuid)
            except RiotAuthError:
                raise
            except RiotAPIError as exc:
                logger.warning("Spectator check failed for %s: %s", account.riot_id, exc)
                continue

            if live_game is None:
                continue

            for participant in live_game.participants:
                if participant.puuid:
                    seen_puuids.add(participant.puuid)

            active_match_ids.add(live_game.match_id)

            if self.store.has_prediction(live_game.match_id):
                continue

            prediction = await self._build_prediction(live_game, tracked_map)
            self.store.save_prediction(prediction)

            if self.on_prediction is not None:
                try:
                    ref = await self.on_prediction(prediction)
                    if ref is not None:
                        channel_id, message_id = ref
                        self.store.update_message_ref(
                            live_game.match_id,
                            channel_id=channel_id,
                            message_id=message_id,
                        )
                except Exception:
                    logger.exception(
                        "Failed to deliver Discord prediction for %s", live_game.match_id
                    )

            new_predictions.append(prediction)

        self._active_match_ids = active_match_ids
        return new_predictions

    async def resolve_finished_games(self) -> list[StoredPredictionRecord]:
        """Resolve any pending predictions whose match is no longer active."""
        pending = self.store.list_pending_predictions()
        resolved_records: list[StoredPredictionRecord] = []
        now = datetime.now(timezone.utc)

        for record in pending:
            if record.game_id in self._active_match_ids:
                continue

            try:
                match_dto = await self.riot_client.get_match(record.game_id)
            except RiotAuthError:
                raise
            except RiotAPIError as exc:
                logger.warning("Match lookup failed for %s: %s", record.game_id, exc)
                continue

            if match_dto is None:
                try:
                    created_dt = datetime.fromisoformat(record.created_at)
                    if created_dt.tzinfo is None:
                        created_dt = created_dt.replace(tzinfo=timezone.utc)
                    if now - created_dt > timedelta(hours=2):
                        self.store.mark_expired(record.game_id)
                        logger.info("Marked stale prediction %s as EXPIRED", record.game_id)
                except ValueError:
                    pass
                continue

            outcome = await self._parse_match_outcome(record, match_dto)
            self.store.ingest_match_dtos([match_dto])
            updated = self.store.resolve_prediction(outcome)
            if updated is None:
                continue
            resolved_records.append(updated)

            if self.on_outcome is not None:
                stats = self.store.get_accuracy_stats()
                try:
                    await self.on_outcome(updated, outcome, stats)
                except Exception:
                    logger.exception(
                        "Failed to deliver post-game outcome for %s", record.game_id
                    )

        return resolved_records

    async def predict_player_now(
        self, riot_id: str | None = None
    ) -> list[PredictionResult]:
        """On-demand live prediction for `/predict`."""
        if not self.tracked_accounts:
            await self.resolve_tracked_players()

        if riot_id is not None and riot_id.strip():
            parsed = parse_riot_id(riot_id)
            match_acc = next(
                (
                    acc
                    for acc in self.tracked_accounts.values()
                    if acc.riot_id.lower() == parsed.riot_id_lower
                ),
                None,
            )
            if match_acc is None:
                match_acc = await self.riot_client.get_account_by_riot_id(
                    parsed.game_name, parsed.tag_line
                )
            live_game = await self.riot_client.get_active_game(match_acc.puuid)
            if live_game is None:
                return []
            tracked_map = dict(self.tracked_puuid_to_label)
            tracked_map.setdefault(match_acc.puuid, match_acc.riot_id)
            return [await self._build_prediction(live_game, tracked_map)]

        seen_matches: set[str] = set()
        results: list[PredictionResult] = []
        tracked_map = self.tracked_puuid_to_label
        for puuid in self.tracked_accounts:
            live_game = await self.riot_client.get_active_game(puuid)
            if live_game is None or live_game.match_id in seen_matches:
                continue
            seen_matches.add(live_game.match_id)
            results.append(await self._build_prediction(live_game, tracked_map))
        return results

    async def get_tracked_statuses(self) -> list[dict]:
        """Collect current live status, rank, and winrate for all tracked players."""
        if not self.tracked_accounts:
            await self.resolve_tracked_players()

        statuses: list[dict] = []
        for puuid, account in self.tracked_accounts.items():
            entries = await self.riot_client.get_league_entries(puuid)
            live_game = await self.riot_client.get_active_game(puuid)

            queue_id = live_game.queue_id if live_game else 420
            entry = select_league_entry(entries, queue_id)
            rank_str = entry.display_rank if entry else "Unranked"
            wr_str = (
                f"{entry.winrate * 100:.1f}% over {entry.games}g"
                if entry and entry.games > 0
                else "No ranked games"
            )

            item: dict = {
                "riot_id": account.riot_id,
                "puuid": puuid,
                "in_game": live_game is not None,
                "rank": rank_str,
                "winrate": wr_str,
            }
            if live_game is not None:
                part = next(
                    (p for p in live_game.participants if p.puuid == puuid), None
                )
                if live_game.game_start_time_ms <= 0:
                    elapsed = "Loading screen"
                else:
                    mins, secs = divmod(max(0, live_game.game_length_sec), 60)
                    elapsed = f"{mins:02d}:{secs:02d}"
                item.update(
                    {
                        "queue_name": live_game.queue_name,
                        "champion_name": part.champion_name if part else "Unknown",
                        "elapsed": elapsed,
                    }
                )
            statuses.append(item)
        return statuses

    async def _build_prediction(
        self, live_game: LiveGame, tracked_map: dict[str, str]
    ) -> PredictionResult:
        lobby_ctx = await self.riot_client.fetch_lobby_context(
            live_game,
            tracked_puuids=set(tracked_map),
            recent_per_player=self.config.recent_matches_per_player,
            max_match_fetches=self.config.max_match_fetches_per_game,
        )
        if lobby_ctx.fetched_matches:
            self.store.ingest_match_dtos(lobby_ctx.fetched_matches)
        empirical = self.store.get_empirical_champion_stats(
            [p.champion_id for p in live_game.participants]
        )
        return predict_game(
            live_game,
            tracked_puuid_to_label=tracked_map,
            league_map=lobby_ctx.league_map,
            mastery_map=lobby_ctx.mastery_map,
            recent_map=lobby_ctx.recent_map,
            champion_profiles=lobby_ctx.champion_profiles,
            lobby_relations=lobby_ctx.relations,
            empirical_champ_stats=empirical,
        )

    async def _parse_match_outcome(
        self, record: StoredPredictionRecord, match_dto: dict
    ) -> MatchOutcome:
        await self.riot_client.load_champions()
        info = match_dto.get("info", {})
        duration = int(info.get("gameDuration", 0) or 0)

        tracked_by_puuid = {
            str(tp.get("puuid", "")): str(tp.get("riot_id", "Unknown"))
            for tp in record.tracked_summary
        }

        player_results: list[PlayerMatchResult] = []
        winning_team_id: int | None = None

        for team in info.get("teams", []):
            if bool(team.get("win", False)):
                winning_team_id = int(team.get("teamId", 0) or 0)
                break

        for mp in info.get("participants", []):
            puuid = str(mp.get("puuid", ""))
            team_id = int(mp.get("teamId", 0) or 0)
            if winning_team_id is None and bool(mp.get("win", False)):
                winning_team_id = team_id

            if puuid in tracked_by_puuid:
                champ_id = int(mp.get("championId", 0) or 0)
                champ_name = mp.get("championName") or self.riot_client.get_champion_name(
                    champ_id
                )
                player_results.append(
                    PlayerMatchResult(
                        riot_id=tracked_by_puuid[puuid],
                        puuid=puuid,
                        team_id=team_id,
                        champion_name=str(champ_name),
                        win=bool(mp.get("win", False)),
                        kills=int(mp.get("kills", 0) or 0),
                        deaths=int(mp.get("deaths", 0) or 0),
                        assists=int(mp.get("assists", 0) or 0),
                    )
                )

        if duration < 300 or winning_team_id not in (100, 200):
            return MatchOutcome(
                game_id=record.game_id,
                status="REMAKE",
                winning_team_id=None,
                game_duration_sec=duration,
                player_results=tuple(player_results),
            )

        return MatchOutcome(
            game_id=record.game_id,
            status="RESOLVED",
            winning_team_id=winning_team_id,
            game_duration_sec=duration,
            player_results=tuple(player_results),
        )
