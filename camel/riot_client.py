"""Async Riot Games API & Data Dragon client."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Any
from urllib.parse import quote

import aiohttp

from camel.champions import (
    build_champion_profile_from_ddragon,
    resolve_champion_profile,
)
from camel.models import (
    VALID_ROLES,
    ChampionMastery,
    ChampionProfile,
    LeagueEntry,
    LiveGame,
    LiveParticipant,
    LobbyContext,
    LobbyRelations,
    PlayerPairHistory,
    RecentStats,
    RiotAccount,
)
from camel.rate_limiter import DualWindowRateLimiter

logger = logging.getLogger(__name__)

QUEUE_NAMES: dict[int, str] = {
    0: "Custom Game",
    400: "Normal Draft",
    420: "Ranked Solo/Duo",
    430: "Normal Blind",
    440: "Ranked Flex",
    450: "ARAM",
    480: "Swiftplay",
    490: "Quickplay",
    700: "Clash",
    720: "ARAM Clash",
    900: "URF",
    1700: "Arena",
    1900: "Pick URF",
}

DDRAGON_VERSIONS_URL = "https://ddragon.leagueoflegends.com/api/versions.json"
DDRAGON_CHAMPION_URL = (
    "https://ddragon.leagueoflegends.com/cdn/{version}/data/en_US/champion.json"
)


class RiotAPIError(Exception):
    """Base error for Riot Games API failures."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"Riot API error ({status}): {message}")
        self.status = status
        self.message = message


class RiotAuthError(RiotAPIError):
    """Raised when the Riot API key is missing, expired, or unauthorized (401/403)."""


class RiotRateLimitError(RiotAPIError):
    """Raised when HTTP 429 retries are exhausted."""


class RiotClient:
    """PUUID-native async Riot Games API client with caching and rate limiting."""

    def __init__(
        self,
        api_key: str,
        platform: str,
        regional: str,
        *,
        session: aiohttp.ClientSession | None = None,
        rate_limiter: DualWindowRateLimiter | None = None,
        league_ttl_seconds: float = 300.0,
        mastery_ttl_seconds: float = 600.0,
        match_cache_size: int = 500,
    ) -> None:
        self.api_key = api_key
        self.platform = platform.lower()
        self.regional = regional.lower()
        self._owns_session = session is None
        self._session = session
        self._rate_limiter = rate_limiter or DualWindowRateLimiter()
        self._league_ttl = league_ttl_seconds
        self._mastery_ttl = mastery_ttl_seconds
        self._match_cache_size = match_cache_size

        self._league_cache: dict[str, tuple[float, list[LeagueEntry]]] = {}
        self._mastery_cache: dict[tuple[str, int], tuple[float, ChampionMastery]] = {}
        self._match_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

        self._champions: dict[int, str] = {}
        self._champion_profiles: dict[int, ChampionProfile] = {}
        self._champions_loaded_at: float = 0.0
        self._champions_ttl: float = 86400.0

    async def __aenter__(self) -> RiotClient:
        await self._ensure_session()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=15.0)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        return self._session

    async def close(self) -> None:
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()

    def _platform_url(self, path: str) -> str:
        return f"https://{self.platform}.api.riotgames.com{path}"

    def _regional_url(self, path: str) -> str:
        return f"https://{self.regional}.api.riotgames.com{path}"

    async def _request(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        allow_404: bool = False,
        max_retries: int = 3,
    ) -> Any:
        session = await self._ensure_session()
        headers = {"X-Riot-Token": self.api_key}

        for attempt in range(max_retries + 1):
            await self._rate_limiter.acquire()
            try:
                async with session.get(url, headers=headers, params=params) as resp:
                    status = resp.status
                    if status == 200:
                        return await resp.json()
                    if status == 404 and allow_404:
                        return None
                    body_text = await resp.text()

                    if status in (401, 403):
                        raise RiotAuthError(status, body_text or "Unauthorized Riot API key")

                    if status == 429:
                        retry_after = float(resp.headers.get("Retry-After", "2") or 2)
                        await self._rate_limiter.penalize(retry_after)
                        if attempt < max_retries:
                            logger.warning(
                                "Riot API 429 rate limited on %s; retrying after %.2fs",
                                url,
                                retry_after,
                            )
                            await asyncio.sleep(max(0.5, retry_after))
                            continue
                        raise RiotRateLimitError(status, body_text or "Rate limit exceeded")

                    if 500 <= status < 600 and attempt < max_retries:
                        backoff = 0.75 * (2**attempt)
                        logger.warning(
                            "Riot API %s error on %s; retrying in %.2fs",
                            status,
                            url,
                            backoff,
                        )
                        await asyncio.sleep(backoff)
                        continue

                    raise RiotAPIError(status, body_text or resp.reason or "Request failed")
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if attempt < max_retries:
                    backoff = 0.75 * (2**attempt)
                    logger.warning(
                        "Network error calling %s (%s); retrying in %.2fs",
                        url,
                        exc,
                        backoff,
                    )
                    await asyncio.sleep(backoff)
                    continue
                raise RiotAPIError(0, str(exc)) from exc

        raise RiotAPIError(0, "Unreachable retry exit")

    async def load_champions(self, force: bool = False) -> dict[int, str]:
        """Load or refresh champion ID -> name mapping from Data Dragon."""
        now = time.monotonic()
        if (
            not force
            and self._champions
            and (now - self._champions_loaded_at) < self._champions_ttl
        ):
            return self._champions

        session = await self._ensure_session()
        try:
            async with session.get(DDRAGON_VERSIONS_URL) as ver_resp:
                if ver_resp.status != 200:
                    raise RiotAPIError(ver_resp.status, "Failed to fetch Data Dragon versions")
                versions = await ver_resp.json()
            latest = versions[0]
            async with session.get(DDRAGON_CHAMPION_URL.format(version=latest)) as champ_resp:
                if champ_resp.status != 200:
                    raise RiotAPIError(
                        champ_resp.status, "Failed to fetch Data Dragon champions"
                    )
                payload = await champ_resp.json()
            mapping: dict[int, str] = {}
            profiles: dict[int, ChampionProfile] = {}
            for champ_data in payload.get("data", {}).values():
                key = champ_data.get("key")
                name = champ_data.get("name")
                if key is not None and name:
                    cid = int(key)
                    mapping[cid] = str(name)
                    try:
                        profiles[cid] = build_champion_profile_from_ddragon(champ_data)
                    except Exception as exc:
                        logger.debug("Skipping profile parse for %s: %s", name, exc)
            if mapping:
                self._champions = mapping
                self._champion_profiles = profiles
                self._champions_loaded_at = now
                logger.info("Loaded %d champions from Data Dragon %s", len(mapping), latest)
        except Exception as exc:
            logger.warning("Could not refresh Data Dragon champion map: %s", exc)
        return self._champions

    def get_champion_name(self, champion_id: int) -> str:
        """Resolve a champion ID into its display name with safe fallback."""
        return self._champions.get(champion_id, f"Champion #{champion_id}")

    def get_champion_profile(
        self, champion_id: int, champion_name: str | None = None
    ) -> ChampionProfile:
        """Resolve a ChampionProfile from Data Dragon data or specialist overrides."""
        name = champion_name or self.get_champion_name(champion_id)
        return resolve_champion_profile(champion_id, name, self._champion_profiles)

    def get_champion_profiles(self) -> dict[int, ChampionProfile]:
        """Return a shallow copy of loaded Data Dragon champion profiles."""
        return dict(self._champion_profiles)

    async def get_account_by_riot_id(self, game_name: str, tag_line: str) -> RiotAccount:
        """Resolve Riot ID to PUUID via Account-V1."""
        encoded_name = quote(game_name, safe="")
        encoded_tag = quote(tag_line, safe="")
        url = self._regional_url(
            f"/riot/account/v1/accounts/by-riot-id/{encoded_name}/{encoded_tag}"
        )
        data = await self._request(url)
        return RiotAccount(
            puuid=str(data["puuid"]),
            game_name=str(data.get("gameName", game_name)),
            tag_line=str(data.get("tagLine", tag_line)),
        )

    async def get_active_game(self, puuid: str) -> LiveGame | None:
        """Fetch live Spectator-V5 game for a PUUID, or None if not in game."""
        await self.load_champions()
        encoded_puuid = quote(puuid, safe="")
        url = self._platform_url(
            f"/lol/spectator/v5/active-games/by-summoner/{encoded_puuid}"
        )
        data = await self._request(url, allow_404=True)
        if data is None:
            return None

        queue_id = int(data.get("gameQueueConfigId", 0) or 0)
        queue_name = QUEUE_NAMES.get(queue_id, f"Queue {queue_id}")
        platform_id = str(data.get("platformId", self.platform)).upper()

        participants: list[LiveParticipant] = []
        for raw_p in data.get("participants", []):
            champ_id = int(raw_p.get("championId", 0) or 0)
            riot_id = str(
                raw_p.get("riotId")
                or raw_p.get("summonerName")
                or "Unknown Player"
            )
            participants.append(
                LiveParticipant(
                    puuid=raw_p.get("puuid"),
                    riot_id=riot_id,
                    team_id=int(raw_p.get("teamId", 0) or 0),
                    champion_id=champ_id,
                    champion_name=self.get_champion_name(champ_id),
                    spell1_id=int(raw_p.get("spell1Id", 0) or 0),
                    spell2_id=int(raw_p.get("spell2Id", 0) or 0),
                )
            )

        return LiveGame(
            numeric_game_id=int(data["gameId"]),
            platform_id=platform_id,
            game_mode=str(data.get("gameMode", "CLASSIC")),
            game_type=str(data.get("gameType", "MATCHED_GAME")),
            queue_id=queue_id,
            queue_name=queue_name,
            map_id=int(data.get("mapId", 11) or 11),
            game_start_time_ms=int(data.get("gameStartTime", 0) or 0),
            game_length_sec=int(data.get("gameLength", 0) or 0),
            participants=tuple(participants),
        )

    async def get_league_entries(self, puuid: str) -> list[LeagueEntry]:
        """Fetch ranked league entries for a PUUID with a 5-minute TTL cache."""
        now = time.monotonic()
        cached = self._league_cache.get(puuid)
        if cached is not None and (now - cached[0]) < self._league_ttl:
            return cached[1]

        encoded_puuid = quote(puuid, safe="")
        url = self._platform_url(f"/lol/league/v4/entries/by-puuid/{encoded_puuid}")
        raw_entries = await self._request(url) or []

        entries = [
            LeagueEntry(
                queue_type=str(item.get("queueType", "")),
                tier=str(item.get("tier", "")),
                rank=str(item.get("rank", "")),
                league_points=int(item.get("leaguePoints", 0) or 0),
                wins=int(item.get("wins", 0) or 0),
                losses=int(item.get("losses", 0) or 0),
                hot_streak=bool(item.get("hotStreak", False)),
                veteran=bool(item.get("veteran", False)),
                fresh_blood=bool(item.get("freshBlood", False)),
            )
            for item in raw_entries
        ]
        self._league_cache[puuid] = (now, entries)
        return entries

    async def get_champion_mastery(self, puuid: str, champion_id: int) -> ChampionMastery:
        """Fetch champion mastery for a PUUID & champion ID with a 10-minute TTL cache."""
        cache_key = (puuid, champion_id)
        now = time.monotonic()
        cached = self._mastery_cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self._mastery_ttl:
            return cached[1]

        encoded_puuid = quote(puuid, safe="")
        url = self._platform_url(
            f"/lol/champion-mastery/v4/champion-masteries/by-puuid/{encoded_puuid}"
            f"/by-champion/{champion_id}"
        )
        data = await self._request(url, allow_404=True)
        if data is None:
            mastery = ChampionMastery(
                champion_id=champion_id, champion_level=0, champion_points=0
            )
        else:
            mastery = ChampionMastery(
                champion_id=champion_id,
                champion_level=int(data.get("championLevel", 0) or 0),
                champion_points=int(data.get("championPoints", 0) or 0),
            )
        self._mastery_cache[cache_key] = (now, mastery)
        return mastery

    async def get_recent_match_ids(
        self, puuid: str, *, count: int = 5, queue_type: str | None = None
    ) -> list[str]:
        """Fetch recent Match-V5 match IDs for a PUUID."""
        if count <= 0:
            return []
        encoded_puuid = quote(puuid, safe="")
        url = self._regional_url(f"/lol/match/v5/matches/by-puuid/{encoded_puuid}/ids")
        params: dict[str, Any] = {"start": 0, "count": count}
        if queue_type:
            params["type"] = queue_type
        data = await self._request(url, params=params)
        return [str(item) for item in (data or [])]

    async def get_match(self, match_id: str) -> dict[str, Any] | None:
        """Fetch a Match-V5 match DTO with an LRU cache for immutable completed matches."""
        cached = self._match_cache.get(match_id)
        if cached is not None:
            self._match_cache.move_to_end(match_id)
            return cached

        encoded_id = quote(match_id, safe="")
        url = self._regional_url(f"/lol/match/v5/matches/{encoded_id}")
        data = await self._request(url, allow_404=True)
        if data is not None and self._match_cache_size > 0:
            self._match_cache[match_id] = data
            while len(self._match_cache) > self._match_cache_size:
                self._match_cache.popitem(last=False)
        return data

    async def fetch_lobby_context(
        self,
        game: LiveGame,
        *,
        tracked_puuids: set[str],
        recent_per_player: int = 5,
        max_match_fetches: int = 25,
    ) -> LobbyContext:
        """Gather ranked, mastery, recent-match, role, and relation context for a lobby."""
        participants_with_puuid = [p for p in game.participants if p.puuid]
        league_map: dict[str, list[LeagueEntry]] = {}
        mastery_map: dict[str, ChampionMastery] = {}
        recent_map: dict[str, RecentStats] = {}

        async def _load_league(puuid: str) -> None:
            try:
                league_map[puuid] = await self.get_league_entries(puuid)
            except RiotAuthError:
                raise
            except RiotAPIError as exc:
                logger.warning("League lookup failed for %s: %s", puuid, exc)
                league_map[puuid] = []

        async def _load_mastery(puuid: str, champ_id: int) -> None:
            try:
                mastery_map[puuid] = await self.get_champion_mastery(puuid, champ_id)
            except RiotAuthError:
                raise
            except RiotAPIError as exc:
                logger.warning(
                    "Mastery lookup failed for %s champ %d: %s", puuid, champ_id, exc
                )
                mastery_map[puuid] = ChampionMastery(champion_id=champ_id)

        tasks = []
        for p in participants_with_puuid:
            assert p.puuid is not None
            tasks.append(_load_league(p.puuid))
            tasks.append(_load_mastery(p.puuid, p.champion_id))
        await asyncio.gather(*tasks)

        champion_profiles = {
            p.champion_id: self.get_champion_profile(p.champion_id, p.champion_name)
            for p in game.participants
        }

        if recent_per_player <= 0 or max_match_fetches <= 0:
            return LobbyContext(
                league_map=league_map,
                mastery_map=mastery_map,
                recent_map=recent_map,
                relations=LobbyRelations(),
                champion_profiles=champion_profiles,
                fetched_matches=(),
            )

        queue_type = "ranked" if game.queue_id in (420, 440) else None
        # Prioritize tracked players first, then everyone else.
        ordered_participants = sorted(
            participants_with_puuid,
            key=lambda p: (0 if p.puuid in tracked_puuids else 1),
        )

        async def _load_ids(puuid: str) -> tuple[str, list[str]]:
            try:
                ids = await self.get_recent_match_ids(
                    puuid, count=recent_per_player, queue_type=queue_type
                )
                return puuid, ids
            except RiotAuthError:
                raise
            except RiotAPIError as exc:
                logger.warning("Match ID lookup failed for %s: %s", puuid, exc)
                return puuid, []

        id_results = await asyncio.gather(
            *[_load_ids(p.puuid) for p in ordered_participants if p.puuid]
        )
        per_player_ids: dict[str, list[str]] = dict(id_results)

        # Deduplicate match IDs: tracked players' histories first, then round-robin across others.
        ordered_match_ids: list[str] = []
        seen_match_ids: set[str] = set()

        for p in ordered_participants:
            if p.puuid not in tracked_puuids:
                continue
            for mid in per_player_ids.get(p.puuid, []):
                if mid not in seen_match_ids:
                    seen_match_ids.add(mid)
                    ordered_match_ids.append(mid)

        other_puuids = [
            p.puuid for p in ordered_participants if p.puuid and p.puuid not in tracked_puuids
        ]
        for idx in range(recent_per_player):
            for puuid in other_puuids:
                ids = per_player_ids.get(puuid, [])
                if idx < len(ids):
                    mid = ids[idx]
                    if mid not in seen_match_ids:
                        seen_match_ids.add(mid)
                        ordered_match_ids.append(mid)

        # Cached matches are free; cap only uncached network fetches.
        to_fetch: list[str] = []
        uncached_count = 0
        for mid in ordered_match_ids:
            if mid in self._match_cache:
                to_fetch.append(mid)
            elif uncached_count < max_match_fetches:
                to_fetch.append(mid)
                uncached_count += 1

        async def _load_match(mid: str) -> tuple[str, dict[str, Any] | None]:
            try:
                return mid, await self.get_match(mid)
            except RiotAuthError:
                raise
            except RiotAPIError as exc:
                logger.warning("Match detail lookup failed for %s: %s", mid, exc)
                return mid, None

        match_results = await asyncio.gather(*[_load_match(mid) for mid in to_fetch])
        matches_by_id = {mid: dto for mid, dto in match_results if dto is not None}

        champ_by_puuid = {p.puuid: p.champion_id for p in participants_with_puuid if p.puuid}
        blue_puuids = [p.puuid for p in participants_with_puuid if p.team_id == 100 and p.puuid]
        red_puuids = [p.puuid for p in participants_with_puuid if p.team_id == 200 and p.puuid]

        participant_outcomes: dict[str, list[tuple[int, bool, float, int, str]]] = {
            puuid: [] for puuid in champ_by_puuid
        }
        ally_counts: dict[tuple[int, str, str], list[int]] = {}
        enemy_counts: dict[tuple[str, str], list[int]] = {}
        valid_matches: list[dict[str, Any]] = []

        for dto in matches_by_id.values():
            info = dto.get("info", {})
            duration = int(info.get("gameDuration", 0) or 0)
            if duration < 300:
                continue  # Ignore remakes
            valid_matches.append(dto)
            game_creation = int(info.get("gameCreation", 0) or 0)

            match_team_by_puuid: dict[str, tuple[int, bool]] = {}
            for mp in info.get("participants", []):
                puuid = mp.get("puuid")
                if not puuid:
                    continue
                win = bool(mp.get("win", False))
                match_team = int(mp.get("teamId", 0) or 0)
                if puuid in participant_outcomes:
                    kills = int(mp.get("kills", 0) or 0)
                    deaths = int(mp.get("deaths", 0) or 0)
                    assists = int(mp.get("assists", 0) or 0)
                    kda = (kills + assists) / max(1, deaths)
                    champ_id = int(mp.get("championId", 0) or 0)
                    role = str(mp.get("teamPosition") or "").upper()
                    participant_outcomes[puuid].append(
                        (game_creation, win, kda, champ_id, role)
                    )
                    match_team_by_puuid[puuid] = (match_team, win)

            # Live teammate pairs that played together on the same team in this match
            for live_team_id, team_list in ((100, blue_puuids), (200, red_puuids)):
                for idx, pa in enumerate(team_list):
                    if pa not in match_team_by_puuid:
                        continue
                    ta, wa = match_team_by_puuid[pa]
                    for pb in team_list[idx + 1 :]:
                        if pb not in match_team_by_puuid:
                            continue
                        tb, _ = match_team_by_puuid[pb]
                        if ta == tb and ta in (100, 200):
                            pair_key = (live_team_id, min(pa, pb), max(pa, pb))
                            bucket = ally_counts.setdefault(pair_key, [0, 0])
                            bucket[0] += 1
                            if wa:
                                bucket[1] += 1

            # Live opponent pairs (Blue vs Red) that faced off in this match
            for pa in blue_puuids:
                if pa not in match_team_by_puuid:
                    continue
                ta, wa = match_team_by_puuid[pa]
                for pb in red_puuids:
                    if pb not in match_team_by_puuid:
                        continue
                    tb, _ = match_team_by_puuid[pb]
                    if ta != tb and ta in (100, 200) and tb in (100, 200):
                        bucket = enemy_counts.setdefault((pa, pb), [0, 0])
                        bucket[0] += 1
                        if wa:
                            bucket[1] += 1

        for puuid, rows in participant_outcomes.items():
            if not rows:
                continue
            rows.sort(key=lambda item: item[0], reverse=True)
            games = len(rows)
            wins = sum(1 for _, win, _, _, _ in rows if win)
            losses = games - wins
            avg_kda = sum(kda for _, _, kda, _, _ in rows) / games

            # Streak from most recent game backward.
            first_win = rows[0][1]
            streak = 0
            for _, win, _, _, _ in rows:
                if win == first_win:
                    streak += 1 if first_win else -1
                else:
                    break

            current_champ = champ_by_puuid[puuid]
            champ_rows = [row for row in rows if row[3] == current_champ]
            champ_games = len(champ_rows)
            champ_wins = sum(1 for _, win, _, _, _ in champ_rows if win)

            role_hist: dict[str, int] = {}
            for _, _, _, _, role in rows:
                if role in VALID_ROLES:
                    role_hist[role] = role_hist.get(role, 0) + 1
            role_counts = tuple(sorted(role_hist.items()))

            recent_map[puuid] = RecentStats(
                games=games,
                wins=wins,
                losses=losses,
                avg_kda=avg_kda,
                streak=streak,
                champ_games=champ_games,
                champ_wins=champ_wins,
                role_counts=role_counts,
            )

        ally_pairs = tuple(
            (team_id, PlayerPairHistory(pa, pb, counts[0], counts[1]))
            for (team_id, pa, pb), counts in sorted(ally_counts.items())
        )
        enemy_pairs = tuple(
            PlayerPairHistory(pa, pb, counts[0], counts[1])
            for (pa, pb), counts in sorted(enemy_counts.items())
        )

        return LobbyContext(
            league_map=league_map,
            mastery_map=mastery_map,
            recent_map=recent_map,
            relations=LobbyRelations(ally_pairs=ally_pairs, enemy_pairs=enemy_pairs),
            champion_profiles=champion_profiles,
            fetched_matches=tuple(valid_matches),
        )
