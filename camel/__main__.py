"""CLI entrypoint for CAMEL."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from camel.bot import CamelBot
from camel.config import Config
from camel.predictor import select_league_entry
from camel.riot_client import RiotAPIError, RiotClient


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )


async def _run_check(config: Config) -> int:
    print(f"Platform: {config.riot_platform.upper()} (Regional: {config.riot_regional})")
    print(
        "Tracked Players: "
        + ", ".join(player.riot_id for player in config.tracked_players)
    )

    async with RiotClient(
        api_key=config.riot_api_key,
        platform=config.riot_platform,
        regional=config.riot_regional,
    ) as client:
        champions = await client.load_champions()
        print(f"Data Dragon champions loaded: {len(champions)}")

        for player in config.tracked_players:
            try:
                account = await client.get_account_by_riot_id(
                    player.game_name, player.tag_line
                )
            except RiotAPIError as exc:
                print(f"[FAIL] {player.riot_id}: {exc}")
                return 1

            entries = await client.get_league_entries(account.puuid)
            active_game = await client.get_active_game(account.puuid)
            entry = select_league_entry(
                entries, active_game.queue_id if active_game else 420
            )
            rank_text = entry.display_rank if entry else "Unranked"
            if active_game is not None:
                part = next(
                    (p for p in active_game.participants if p.puuid == account.puuid),
                    None,
                )
                champ = part.champion_name if part else "Unknown"
                game_text = f"IN GAME ({active_game.queue_name} as {champ}, id={active_game.match_id})"
            else:
                game_text = "Not in game"

            print(
                f"[OK] {account.riot_id} | PUUID={account.puuid[:12]}... | {rank_text} | {game_text}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="camel",
        description="CAMEL Discord bot for live League of Legends win-probability alerts.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate .env, Riot API key, Data Dragon, and tracked players without launching Discord.",
    )
    args = parser.parse_args(argv)

    try:
        config = Config.from_env(require_discord=not args.check)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    _configure_logging(config.log_level)

    if args.check:
        return asyncio.run(_run_check(config))

    assert config.discord_token is not None
    bot = CamelBot(config)
    bot.run(config.discord_token, log_handler=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
