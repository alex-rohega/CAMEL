"""Configuration loading and validation for CAMEL."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PLATFORM_TO_REGIONAL: dict[str, str] = {
    "na1": "americas",
    "br1": "americas",
    "la1": "americas",
    "la2": "americas",
    "euw1": "europe",
    "eun1": "europe",
    "tr1": "europe",
    "ru": "europe",
    "me1": "europe",
    "kr": "asia",
    "jp1": "asia",
    "oc1": "sea",
    "ph2": "sea",
    "sg2": "sea",
    "th2": "sea",
    "tw2": "sea",
    "vn2": "sea",
}

DEFAULT_TRACKED_PLAYERS: tuple[str, ...] = (
    "HaterNoobIntAcc#4040",
    "goy manager#torah",
)


@dataclass(frozen=True)
class TrackedPlayerConfig:
    """Configured Riot ID to track."""

    game_name: str
    tag_line: str

    @property
    def riot_id(self) -> str:
        return f"{self.game_name}#{self.tag_line}"

    @property
    def riot_id_lower(self) -> str:
        return self.riot_id.lower()


def parse_riot_id(raw: str) -> TrackedPlayerConfig:
    """Parse a Riot ID such as 'goy manager#torah' or 'goy manager #torah'."""
    cleaned = raw.strip()
    if "#" not in cleaned:
        raise ValueError(f"Invalid Riot ID {raw!r}: expected 'GameName#TagLine'.")
    game_name, tag_line = cleaned.rsplit("#", 1)
    game_name = game_name.strip()
    tag_line = tag_line.strip()
    if not game_name or not tag_line:
        raise ValueError(
            f"Invalid Riot ID {raw!r}: both game name and tag line must be non-empty."
        )
    return TrackedPlayerConfig(game_name=game_name, tag_line=tag_line)


def parse_tracked_players(raw: str) -> tuple[TrackedPlayerConfig, ...]:
    """Parse a comma-separated list of Riot IDs, deduplicating case-insensitively."""
    players: list[TrackedPlayerConfig] = []
    seen: set[str] = set()
    for part in raw.split(","):
        if not part.strip():
            continue
        parsed = parse_riot_id(part)
        key = parsed.riot_id_lower
        if key not in seen:
            seen.add(key)
            players.append(parsed)
    if not players:
        raise ValueError("At least one tracked player must be configured.")
    return tuple(players)


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


@dataclass(frozen=True)
class Config:
    """Validated runtime configuration for CAMEL."""

    discord_token: str | None
    discord_channel_id: int | None
    discord_guild_id: int | None
    riot_api_key: str
    riot_platform: str
    riot_regional: str
    tracked_players: tuple[TrackedPlayerConfig, ...]
    poll_interval_seconds: int
    recent_matches_per_player: int
    max_match_fetches_per_game: int
    db_path: Path
    log_level: str

    @classmethod
    def from_env(cls, require_discord: bool = True) -> Config:
        """Load and validate configuration from environment variables and .env."""
        load_dotenv()

        riot_api_key = os.getenv("RIOT_API_KEY", "").strip()
        if not riot_api_key:
            raise ValueError("Missing required environment variable: RIOT_API_KEY")

        discord_token = os.getenv("DISCORD_TOKEN", "").strip() or None
        raw_channel = os.getenv("DISCORD_CHANNEL_ID", "").strip()
        discord_channel_id: int | None = None
        if raw_channel:
            try:
                discord_channel_id = int(raw_channel)
            except ValueError as exc:
                raise ValueError(
                    f"DISCORD_CHANNEL_ID must be an integer, got {raw_channel!r}."
                ) from exc

        if require_discord:
            if not discord_token:
                raise ValueError("Missing required environment variable: DISCORD_TOKEN")
            if discord_channel_id is None:
                raise ValueError("Missing required environment variable: DISCORD_CHANNEL_ID")

        raw_guild = os.getenv("DISCORD_GUILD_ID", "").strip()
        discord_guild_id: int | None = None
        if raw_guild:
            try:
                discord_guild_id = int(raw_guild)
            except ValueError as exc:
                raise ValueError(
                    f"DISCORD_GUILD_ID must be an integer, got {raw_guild!r}."
                ) from exc

        riot_platform = os.getenv("RIOT_PLATFORM", "la1").strip().lower()
        if riot_platform not in PLATFORM_TO_REGIONAL:
            supported = ", ".join(sorted(PLATFORM_TO_REGIONAL))
            raise ValueError(
                f"Unsupported RIOT_PLATFORM {riot_platform!r}. Supported: {supported}"
            )
        riot_regional = PLATFORM_TO_REGIONAL[riot_platform]

        raw_tracked = os.getenv("TRACKED_PLAYERS", "").strip()
        if raw_tracked:
            tracked_players = parse_tracked_players(raw_tracked)
        else:
            tracked_players = tuple(parse_riot_id(item) for item in DEFAULT_TRACKED_PLAYERS)

        poll_interval_seconds = max(15, _parse_int_env("POLL_INTERVAL_SECONDS", 60))
        recent_matches_per_player = max(
            0, min(10, _parse_int_env("RECENT_MATCHES_PER_PLAYER", 5))
        )
        max_match_fetches_per_game = max(
            0, min(60, _parse_int_env("MAX_MATCH_FETCHES_PER_GAME", 25))
        )

        db_path = Path(os.getenv("DB_PATH", "data/camel.db").strip() or "data/camel.db")
        log_level = (os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper()

        return cls(
            discord_token=discord_token,
            discord_channel_id=discord_channel_id,
            discord_guild_id=discord_guild_id,
            riot_api_key=riot_api_key,
            riot_platform=riot_platform,
            riot_regional=riot_regional,
            tracked_players=tracked_players,
            poll_interval_seconds=poll_interval_seconds,
            recent_matches_per_player=recent_matches_per_player,
            max_match_fetches_per_game=max_match_fetches_per_game,
            db_path=db_path,
            log_level=log_level,
        )
