"""Discord bot client, slash commands, and background polling loop for CAMEL."""

from __future__ import annotations

import logging
from typing import Optional

import discord
from discord import app_commands
from discord.ext import tasks

from camel.config import Config
from camel.embeds import (
    build_accuracy_embed,
    build_history_embed,
    build_live_prediction_embed,
    build_post_game_embed,
    build_status_embed,
)
from camel.models import AccuracyStats, MatchOutcome, PredictionResult, StoredPredictionRecord
from camel.monitor import GameMonitor
from camel.riot_client import RiotAPIError, RiotAuthError, RiotClient
from camel.storage import PredictionStore

logger = logging.getLogger(__name__)


class CamelBot(discord.Client):
    """CAMEL Discord bot that monitors live LoL games and posts win predictions."""

    def __init__(self, config: Config) -> None:
        intents = discord.Intents.default()
        super().__init__(intents=intents)

        self.config = config
        self.tree = app_commands.CommandTree(self)
        self.store = PredictionStore(config.db_path)
        self.riot_client = RiotClient(
            api_key=config.riot_api_key,
            platform=config.riot_platform,
            regional=config.riot_regional,
        )
        self.monitor = GameMonitor(
            config=config,
            riot_client=self.riot_client,
            store=self.store,
            on_prediction=self._handle_prediction,
            on_outcome=self._handle_outcome,
            on_auth_error=self._handle_auth_error,
        )
        self._register_commands()

    def _register_commands(self) -> None:
        async def player_autocomplete(
            interaction: discord.Interaction, current: str
        ) -> list[app_commands.Choice[str]]:
            del interaction
            needle = current.strip().lower()
            choices: list[app_commands.Choice[str]] = []
            for player in self.config.tracked_players:
                if not needle or needle in player.riot_id_lower:
                    choices.append(
                        app_commands.Choice(name=player.riot_id, value=player.riot_id)
                    )
            return choices[:25]

        @self.tree.command(
            name="predict",
            description="Predict the live game win probability for tracked players or a Riot ID.",
        )
        @app_commands.describe(
            player="Optional Riot ID (e.g. 'goy manager#torah'). Defaults to tracked players."
        )
        @app_commands.autocomplete(player=player_autocomplete)
        async def predict_cmd(
            interaction: discord.Interaction, player: Optional[str] = None
        ) -> None:
            await interaction.response.defer()
            try:
                predictions = await self.monitor.predict_player_now(player)
            except ValueError as exc:
                await interaction.followup.send(str(exc), ephemeral=True)
                return
            except RiotAuthError:
                await interaction.followup.send(
                    "Riot API authentication failed (401/403). Please refresh `RIOT_API_KEY`.",
                    ephemeral=True,
                )
                return
            except RiotAPIError as exc:
                await interaction.followup.send(
                    f"Riot API error while fetching live game: `{exc.message}`",
                    ephemeral=True,
                )
                return

            if not predictions:
                target = player or " and ".join(
                    p.riot_id for p in self.config.tracked_players
                )
                await interaction.followup.send(
                    f"No active live game found for **{target}** on `{self.config.riot_platform.upper()}`."
                )
                return

            embeds = [build_live_prediction_embed(pred) for pred in predictions[:10]]
            await interaction.followup.send(embeds=embeds)

        @self.tree.command(
            name="status",
            description="Show live-game status and ranked standing for tracked players.",
        )
        async def status_cmd(interaction: discord.Interaction) -> None:
            await interaction.response.defer()
            try:
                statuses = await self.monitor.get_tracked_statuses()
            except RiotAuthError:
                await interaction.followup.send(
                    "Riot API authentication failed (401/403). Please refresh `RIOT_API_KEY`.",
                    ephemeral=True,
                )
                return
            except RiotAPIError as exc:
                await interaction.followup.send(
                    f"Riot API error while fetching statuses: `{exc.message}`",
                    ephemeral=True,
                )
                return

            await interaction.followup.send(embed=build_status_embed(statuses))

        @self.tree.command(
            name="accuracy",
            description="Show CAMEL's live prediction accuracy and calibration stats.",
        )
        async def accuracy_cmd(interaction: discord.Interaction) -> None:
            stats = self.store.get_accuracy_stats()
            await interaction.response.send_message(embed=build_accuracy_embed(stats))

        @self.tree.command(
            name="history",
            description="Show recent CAMEL live-game predictions.",
        )
        @app_commands.describe(limit="Number of recent predictions to show (1-20).")
        async def history_cmd(
            interaction: discord.Interaction, limit: app_commands.Range[int, 1, 20] = 10
        ) -> None:
            records = self.store.get_recent_predictions(limit=limit)
            await interaction.response.send_message(embed=build_history_embed(records))

    async def setup_hook(self) -> None:
        await self.riot_client.load_champions()
        try:
            await self.monitor.resolve_tracked_players()
        except RiotAuthError:
            logger.error("Riot API key rejected during startup player resolution.")
        except RiotAPIError as exc:
            logger.warning("Could not pre-resolve tracked players on startup: %s", exc)

        if self.config.discord_guild_id is not None:
            guild = discord.Object(id=self.config.discord_guild_id)
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
            logger.info("Synced slash commands to guild %s", self.config.discord_guild_id)
        else:
            await self.tree.sync()
            logger.info("Synced global slash commands.")

        self.poll_loop.change_interval(seconds=self.config.poll_interval_seconds)
        self.poll_loop.start()

    async def on_ready(self) -> None:
        logger.info("CAMEL connected as %s (id=%s)", self.user, getattr(self.user, "id", "?"))

    async def _get_alert_channel(self) -> discord.abc.Messageable | None:
        if self.config.discord_channel_id is None:
            return None
        channel = self.get_channel(self.config.discord_channel_id)
        if channel is None:
            try:
                channel = await self.fetch_channel(self.config.discord_channel_id)
            except discord.DiscordException as exc:
                logger.error(
                    "Unable to access DISCORD_CHANNEL_ID=%s: %s",
                    self.config.discord_channel_id,
                    exc,
                )
                return None
        if isinstance(channel, discord.abc.Messageable):
            return channel
        logger.error("Channel %s is not messageable.", self.config.discord_channel_id)
        return None

    async def _handle_prediction(
        self, prediction: PredictionResult
    ) -> tuple[int, int] | None:
        channel = await self._get_alert_channel()
        if channel is None:
            return None
        embed = build_live_prediction_embed(prediction)
        message = await channel.send(embed=embed)
        return message.channel.id, message.id

    async def _handle_outcome(
        self,
        record: StoredPredictionRecord,
        outcome: MatchOutcome,
        stats: AccuracyStats,
    ) -> None:
        channel = await self._get_alert_channel()
        if channel is None:
            return
        embed = build_post_game_embed(record, outcome, stats)
        if record.message_id is not None and hasattr(channel, "get_partial_message"):
            try:
                partial = channel.get_partial_message(record.message_id)
                await partial.reply(embed=embed, mention_author=False)
                return
            except discord.DiscordException as exc:
                logger.warning(
                    "Could not reply to original message %s (%s); sending standalone.",
                    record.message_id,
                    exc,
                )
        await channel.send(embed=embed)

    async def _handle_auth_error(self, error: RiotAuthError) -> None:
        channel = await self._get_alert_channel()
        if channel is None:
            return
        embed = discord.Embed(
            title="⚠️ CAMEL Riot API Key Expired or Unauthorized",
            description=(
                f"Riot Games API returned `{error.status}`. "
                "If you are using a 24-hour development key, generate a new key and update `RIOT_API_KEY`."
            ),
            color=discord.Color.orange(),
        )
        await channel.send(embed=embed)

    @tasks.loop(seconds=60)
    async def poll_loop(self) -> None:
        await self.monitor.poll_once()

    @poll_loop.before_loop
    async def _before_poll_loop(self) -> None:
        await self.wait_until_ready()

    @poll_loop.error
    async def _on_poll_error(self, error: BaseException) -> None:
        logger.exception("Unhandled error in CAMEL poll loop: %s", error)

    async def close(self) -> None:
        if self.poll_loop.is_running():
            self.poll_loop.cancel()
        await self.riot_client.close()
        self.store.close()
        await super().close()
