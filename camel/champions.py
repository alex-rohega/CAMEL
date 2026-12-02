"""Champion trait profiles, team composition scoring, and cross-team draft matchups."""

from __future__ import annotations

import re
from typing import Any

from camel.models import ChampionProfile, EmpiricalChampionStats, TeamCompSummary


def normalize_champ_name(name: str) -> str:
    """Normalize a champion name for reliable override matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# Curated specialist trait overrides merged on top of Data Dragon baseline stats.
SPECIALIST_OVERRIDES: dict[str, dict[str, Any]] = {
    # Tracked players' signature champions
    "akshan": {
        "physical_damage": 0.90,
        "magic_damage": 0.10,
        "durability": 0.25,
        "burst_dive": 0.65,
        "tank_shred": 0.55,
        "range_poke": 0.50,
        "difficulty": 0.72,
        "is_ranged": True,
        "likely_roles": ("MIDDLE", "TOP"),
    },
    "varus": {
        "physical_damage": 0.72,
        "magic_damage": 0.28,
        "durability": 0.22,
        "engage_cc": 0.58,
        "tank_shred": 0.72,
        "range_poke": 0.85,
        "is_ranged": True,
        "likely_roles": ("BOTTOM", "MIDDLE"),
    },
    "ksante": {
        "physical_damage": 0.78,
        "magic_damage": 0.22,
        "durability": 0.85,
        "engage_cc": 0.72,
        "peel_disengage": 0.65,
        "anti_ad": 0.60,
        "difficulty": 0.82,
        "is_ranged": False,
        "likely_roles": ("TOP",),
    },
    "rengar": {
        "physical_damage": 0.90,
        "magic_damage": 0.10,
        "durability": 0.35,
        "burst_dive": 0.95,
        "difficulty": 0.78,
        "is_ranged": False,
        "likely_roles": ("JUNGLE", "TOP"),
    },
    "darius": {
        "physical_damage": 0.95,
        "magic_damage": 0.05,
        "durability": 0.72,
        "engage_cc": 0.45,
        "tank_shred": 0.70,
        "is_ranged": False,
        "likely_roles": ("TOP",),
    },
    "garen": {
        "physical_damage": 0.82,
        "magic_damage": 0.18,
        "durability": 0.75,
        "tank_shred": 0.55,
        "difficulty": 0.20,
        "is_ranged": False,
        "likely_roles": ("TOP", "MIDDLE"),
    },
    # Anti-AD / Armor tanks & wardens
    "malphite": {
        "physical_damage": 0.20,
        "magic_damage": 0.80,
        "durability": 0.88,
        "engage_cc": 0.95,
        "anti_ad": 0.95,
        "difficulty": 0.20,
        "is_ranged": False,
        "likely_roles": ("TOP", "MIDDLE", "UTILITY"),
    },
    "rammus": {
        "physical_damage": 0.25,
        "magic_damage": 0.75,
        "durability": 0.90,
        "engage_cc": 0.82,
        "anti_ad": 0.98,
        "difficulty": 0.25,
        "is_ranged": False,
        "likely_roles": ("JUNGLE",),
    },
    "ornn": {
        "physical_damage": 0.35,
        "magic_damage": 0.65,
        "durability": 0.92,
        "engage_cc": 0.90,
        "peel_disengage": 0.60,
        "anti_ad": 0.70,
        "anti_ap": 0.60,
        "is_ranged": False,
        "likely_roles": ("TOP",),
    },
    "poppy": {
        "physical_damage": 0.85,
        "magic_damage": 0.15,
        "durability": 0.80,
        "engage_cc": 0.65,
        "peel_disengage": 0.92,
        "anti_ad": 0.75,
        "is_ranged": False,
        "likely_roles": ("JUNGLE", "TOP", "UTILITY"),
    },
    "taric": {
        "physical_damage": 0.30,
        "magic_damage": 0.70,
        "durability": 0.78,
        "peel_disengage": 0.92,
        "anti_ad": 0.82,
        "is_ranged": False,
        "likely_roles": ("UTILITY",),
    },
    # Anti-AP tanks / bruisers
    "galio": {
        "physical_damage": 0.10,
        "magic_damage": 0.90,
        "durability": 0.80,
        "engage_cc": 0.85,
        "peel_disengage": 0.75,
        "anti_ap": 0.95,
        "is_ranged": False,
        "likely_roles": ("MIDDLE", "UTILITY"),
    },
    "kassadin": {
        "physical_damage": 0.08,
        "magic_damage": 0.92,
        "durability": 0.38,
        "burst_dive": 0.88,
        "anti_ap": 0.90,
        "difficulty": 0.65,
        "is_ranged": False,
        "likely_roles": ("MIDDLE",),
    },
    "drmundo": {
        "physical_damage": 0.45,
        "magic_damage": 0.55,
        "durability": 0.92,
        "anti_ap": 0.78,
        "anti_ad": 0.60,
        "is_ranged": False,
        "likely_roles": ("TOP", "JUNGLE"),
    },
    "maokai": {
        "physical_damage": 0.12,
        "magic_damage": 0.88,
        "durability": 0.88,
        "engage_cc": 0.90,
        "peel_disengage": 0.80,
        "anti_ap": 0.72,
        "is_ranged": False,
        "likely_roles": ("UTILITY", "JUNGLE", "TOP"),
    },
    # Tank shredders
    "vayne": {
        "physical_damage": 0.78,
        "magic_damage": 0.22,
        "durability": 0.20,
        "tank_shred": 0.98,
        "difficulty": 0.75,
        "is_ranged": True,
        "likely_roles": ("BOTTOM", "TOP"),
    },
    "kogmaw": {
        "physical_damage": 0.50,
        "magic_damage": 0.50,
        "durability": 0.18,
        "tank_shred": 0.96,
        "range_poke": 0.72,
        "is_ranged": True,
        "likely_roles": ("BOTTOM",),
    },
    "fiora": {
        "physical_damage": 0.85,
        "magic_damage": 0.15,
        "durability": 0.52,
        "burst_dive": 0.65,
        "tank_shred": 0.95,
        "difficulty": 0.80,
        "is_ranged": False,
        "likely_roles": ("TOP",),
    },
    "gwen": {
        "physical_damage": 0.12,
        "magic_damage": 0.88,
        "durability": 0.55,
        "burst_dive": 0.65,
        "tank_shred": 0.92,
        "difficulty": 0.65,
        "is_ranged": False,
        "likely_roles": ("TOP", "JUNGLE"),
    },
    "brand": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.20,
        "tank_shred": 0.88,
        "range_poke": 0.75,
        "is_ranged": True,
        "likely_roles": ("JUNGLE", "UTILITY", "MIDDLE"),
    },
    "trundle": {
        "physical_damage": 0.92,
        "magic_damage": 0.08,
        "durability": 0.70,
        "tank_shred": 0.88,
        "peel_disengage": 0.55,
        "is_ranged": False,
        "likely_roles": ("TOP", "JUNGLE"),
    },
    # Heavy engage
    "amumu": {
        "physical_damage": 0.15,
        "magic_damage": 0.85,
        "durability": 0.82,
        "engage_cc": 0.96,
        "tank_shred": 0.55,
        "is_ranged": False,
        "likely_roles": ("JUNGLE", "UTILITY"),
    },
    "nautilus": {
        "physical_damage": 0.15,
        "magic_damage": 0.85,
        "durability": 0.82,
        "engage_cc": 0.96,
        "peel_disengage": 0.75,
        "is_ranged": False,
        "likely_roles": ("UTILITY",),
    },
    "leona": {
        "physical_damage": 0.18,
        "magic_damage": 0.82,
        "durability": 0.86,
        "engage_cc": 0.96,
        "peel_disengage": 0.65,
        "anti_ad": 0.65,
        "is_ranged": False,
        "likely_roles": ("UTILITY",),
    },
    "rell": {
        "physical_damage": 0.20,
        "magic_damage": 0.80,
        "durability": 0.85,
        "engage_cc": 0.95,
        "peel_disengage": 0.70,
        "is_ranged": False,
        "likely_roles": ("UTILITY",),
    },
    "sejuani": {
        "physical_damage": 0.28,
        "magic_damage": 0.72,
        "durability": 0.88,
        "engage_cc": 0.92,
        "peel_disengage": 0.70,
        "is_ranged": False,
        "likely_roles": ("JUNGLE", "TOP"),
    },
    "zac": {
        "physical_damage": 0.10,
        "magic_damage": 0.90,
        "durability": 0.88,
        "engage_cc": 0.92,
        "is_ranged": False,
        "likely_roles": ("JUNGLE", "TOP"),
    },
    "jarvaniv": {
        "physical_damage": 0.88,
        "magic_damage": 0.12,
        "durability": 0.68,
        "engage_cc": 0.88,
        "burst_dive": 0.72,
        "is_ranged": False,
        "likely_roles": ("JUNGLE",),
    },
    "monkeyking": {
        "physical_damage": 0.90,
        "magic_damage": 0.10,
        "durability": 0.62,
        "engage_cc": 0.85,
        "burst_dive": 0.76,
        "anti_ad": 0.65,
        "is_ranged": False,
        "likely_roles": ("JUNGLE", "TOP"),
    },
    "alistar": {
        "physical_damage": 0.15,
        "magic_damage": 0.85,
        "durability": 0.90,
        "engage_cc": 0.92,
        "peel_disengage": 0.85,
        "is_ranged": False,
        "likely_roles": ("UTILITY",),
    },
    # Peel & disengage
    "janna": {
        "physical_damage": 0.10,
        "magic_damage": 0.90,
        "durability": 0.24,
        "peel_disengage": 0.98,
        "range_poke": 0.48,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    "lulu": {
        "physical_damage": 0.12,
        "magic_damage": 0.88,
        "durability": 0.25,
        "peel_disengage": 0.95,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    "braum": {
        "physical_damage": 0.20,
        "magic_damage": 0.80,
        "durability": 0.86,
        "engage_cc": 0.65,
        "peel_disengage": 0.95,
        "anti_ad": 0.72,
        "is_ranged": False,
        "likely_roles": ("UTILITY",),
    },
    "milio": {
        "physical_damage": 0.08,
        "magic_damage": 0.92,
        "durability": 0.22,
        "peel_disengage": 0.94,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    "thresh": {
        "physical_damage": 0.22,
        "magic_damage": 0.78,
        "durability": 0.70,
        "engage_cc": 0.82,
        "peel_disengage": 0.88,
        "difficulty": 0.75,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    # Dive & assassins
    "zed": {
        "physical_damage": 0.95,
        "magic_damage": 0.05,
        "durability": 0.25,
        "burst_dive": 0.95,
        "difficulty": 0.82,
        "is_ranged": False,
        "likely_roles": ("MIDDLE", "JUNGLE"),
    },
    "khazix": {
        "physical_damage": 0.94,
        "magic_damage": 0.06,
        "durability": 0.25,
        "burst_dive": 0.94,
        "difficulty": 0.65,
        "is_ranged": False,
        "likely_roles": ("JUNGLE",),
    },
    "talon": {
        "physical_damage": 0.96,
        "magic_damage": 0.04,
        "durability": 0.26,
        "burst_dive": 0.94,
        "is_ranged": False,
        "likely_roles": ("MIDDLE", "JUNGLE"),
    },
    "diana": {
        "physical_damage": 0.12,
        "magic_damage": 0.88,
        "durability": 0.45,
        "engage_cc": 0.72,
        "burst_dive": 0.88,
        "is_ranged": False,
        "likely_roles": ("JUNGLE", "MIDDLE"),
    },
    "nocturne": {
        "physical_damage": 0.92,
        "magic_damage": 0.08,
        "durability": 0.45,
        "engage_cc": 0.72,
        "burst_dive": 0.88,
        "is_ranged": False,
        "likely_roles": ("JUNGLE",),
    },
    "vi": {
        "physical_damage": 0.92,
        "magic_damage": 0.08,
        "durability": 0.62,
        "engage_cc": 0.85,
        "burst_dive": 0.85,
        "is_ranged": False,
        "likely_roles": ("JUNGLE",),
    },
    "leblanc": {
        "physical_damage": 0.08,
        "magic_damage": 0.92,
        "durability": 0.20,
        "burst_dive": 0.92,
        "difficulty": 0.85,
        "is_ranged": True,
        "likely_roles": ("MIDDLE",),
    },
    "katarina": {
        "physical_damage": 0.28,
        "magic_damage": 0.72,
        "durability": 0.22,
        "burst_dive": 0.94,
        "difficulty": 0.85,
        "is_ranged": False,
        "likely_roles": ("MIDDLE",),
    },
    "irelia": {
        "physical_damage": 0.78,
        "magic_damage": 0.22,
        "durability": 0.48,
        "burst_dive": 0.82,
        "difficulty": 0.80,
        "is_ranged": False,
        "likely_roles": ("TOP", "MIDDLE"),
    },
    "camille": {
        "physical_damage": 0.82,
        "magic_damage": 0.18,
        "durability": 0.52,
        "engage_cc": 0.75,
        "burst_dive": 0.84,
        "tank_shred": 0.70,
        "difficulty": 0.75,
        "is_ranged": False,
        "likely_roles": ("TOP",),
    },
    "yasuo": {
        "physical_damage": 0.90,
        "magic_damage": 0.10,
        "durability": 0.35,
        "burst_dive": 0.75,
        "tank_shred": 0.72,
        "peel_disengage": 0.48,
        "difficulty": 0.85,
        "is_ranged": False,
        "likely_roles": ("MIDDLE", "TOP", "BOTTOM"),
    },
    "yone": {
        "physical_damage": 0.68,
        "magic_damage": 0.32,
        "durability": 0.38,
        "engage_cc": 0.68,
        "burst_dive": 0.85,
        "tank_shred": 0.68,
        "difficulty": 0.75,
        "is_ranged": False,
        "likely_roles": ("MIDDLE", "TOP"),
    },
    # Poke & artillery
    "xerath": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.18,
        "range_poke": 0.98,
        "is_ranged": True,
        "likely_roles": ("MIDDLE", "UTILITY"),
    },
    "ziggs": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.20,
        "range_poke": 0.95,
        "is_ranged": True,
        "likely_roles": ("BOTTOM", "MIDDLE"),
    },
    "jayce": {
        "physical_damage": 0.88,
        "magic_damage": 0.12,
        "durability": 0.32,
        "burst_dive": 0.62,
        "range_poke": 0.90,
        "difficulty": 0.78,
        "is_ranged": True,
        "likely_roles": ("TOP", "MIDDLE"),
    },
    "ezreal": {
        "physical_damage": 0.76,
        "magic_damage": 0.24,
        "durability": 0.24,
        "range_poke": 0.88,
        "tank_shred": 0.55,
        "difficulty": 0.72,
        "is_ranged": True,
        "likely_roles": ("BOTTOM",),
    },
    "lux": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.20,
        "range_poke": 0.90,
        "peel_disengage": 0.52,
        "is_ranged": True,
        "likely_roles": ("UTILITY", "MIDDLE"),
    },
    "velkoz": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.18,
        "tank_shred": 0.65,
        "range_poke": 0.95,
        "is_ranged": True,
        "likely_roles": ("UTILITY", "MIDDLE"),
    },
    "hwei": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.20,
        "range_poke": 0.88,
        "peel_disengage": 0.55,
        "difficulty": 0.78,
        "is_ranged": True,
        "likely_roles": ("MIDDLE", "UTILITY"),
    },
    # Hypercarries
    "jinx": {
        "physical_damage": 0.95,
        "magic_damage": 0.05,
        "durability": 0.18,
        "tank_shred": 0.88,
        "range_poke": 0.68,
        "is_ranged": True,
        "likely_roles": ("BOTTOM",),
    },
    "kayle": {
        "physical_damage": 0.35,
        "magic_damage": 0.65,
        "durability": 0.30,
        "tank_shred": 0.85,
        "peel_disengage": 0.65,
        "is_ranged": True,
        "likely_roles": ("TOP", "MIDDLE"),
    },
    "smolder": {
        "physical_damage": 0.65,
        "magic_damage": 0.35,
        "durability": 0.20,
        "tank_shred": 0.84,
        "range_poke": 0.72,
        "is_ranged": True,
        "likely_roles": ("BOTTOM", "MIDDLE"),
    },
    "aurelionsol": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.30,
        "tank_shred": 0.80,
        "range_poke": 0.68,
        "is_ranged": True,
        "likely_roles": ("MIDDLE",),
    },
    "aphelios": {
        "physical_damage": 0.94,
        "magic_damage": 0.06,
        "durability": 0.18,
        "tank_shred": 0.88,
        "difficulty": 0.88,
        "is_ranged": True,
        "likely_roles": ("BOTTOM",),
    },
    "twitch": {
        "physical_damage": 0.85,
        "magic_damage": 0.15,
        "durability": 0.16,
        "tank_shred": 0.85,
        "burst_dive": 0.68,
        "is_ranged": True,
        "likely_roles": ("BOTTOM",),
    },
    # Enchanters & sustain
    "soraka": {
        "physical_damage": 0.06,
        "magic_damage": 0.94,
        "durability": 0.22,
        "peel_disengage": 0.82,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    "sona": {
        "physical_damage": 0.06,
        "magic_damage": 0.94,
        "durability": 0.20,
        "peel_disengage": 0.75,
        "engage_cc": 0.60,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    "nami": {
        "physical_damage": 0.06,
        "magic_damage": 0.94,
        "durability": 0.22,
        "peel_disengage": 0.80,
        "engage_cc": 0.62,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    "yuumi": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.15,
        "peel_disengage": 0.78,
        "is_ranged": True,
        "likely_roles": ("UTILITY",),
    },
    "aatrox": {
        "physical_damage": 0.94,
        "magic_damage": 0.06,
        "durability": 0.72,
        "engage_cc": 0.55,
        "is_ranged": False,
        "likely_roles": ("TOP",),
    },
    "vladimir": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.60,
        "burst_dive": 0.72,
        "is_ranged": True,
        "likely_roles": ("MIDDLE", "TOP"),
    },
    "swain": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.70,
        "engage_cc": 0.55,
        "is_ranged": True,
        "likely_roles": ("UTILITY", "MIDDLE", "BOTTOM"),
    },
    # High-skill & staple mages/junglers/ADCs
    "azir": {
        "physical_damage": 0.06,
        "magic_damage": 0.94,
        "durability": 0.26,
        "engage_cc": 0.72,
        "peel_disengage": 0.75,
        "tank_shred": 0.80,
        "difficulty": 0.92,
        "is_ranged": True,
        "likely_roles": ("MIDDLE",),
    },
    "nidalee": {
        "physical_damage": 0.16,
        "magic_damage": 0.84,
        "durability": 0.24,
        "burst_dive": 0.78,
        "range_poke": 0.75,
        "difficulty": 0.90,
        "is_ranged": True,
        "likely_roles": ("JUNGLE",),
    },
    "leesin": {
        "physical_damage": 0.85,
        "magic_damage": 0.15,
        "durability": 0.52,
        "engage_cc": 0.72,
        "burst_dive": 0.78,
        "difficulty": 0.85,
        "is_ranged": False,
        "likely_roles": ("JUNGLE",),
    },
    "draven": {
        "physical_damage": 0.98,
        "magic_damage": 0.02,
        "durability": 0.20,
        "tank_shred": 0.78,
        "difficulty": 0.84,
        "is_ranged": True,
        "likely_roles": ("BOTTOM",),
    },
    "kindred": {
        "physical_damage": 0.92,
        "magic_damage": 0.08,
        "durability": 0.25,
        "tank_shred": 0.82,
        "peel_disengage": 0.68,
        "difficulty": 0.76,
        "is_ranged": True,
        "likely_roles": ("JUNGLE",),
    },
    "orianna": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.24,
        "engage_cc": 0.70,
        "peel_disengage": 0.65,
        "range_poke": 0.70,
        "difficulty": 0.72,
        "is_ranged": True,
        "likely_roles": ("MIDDLE",),
    },
    "syndra": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.22,
        "burst_dive": 0.65,
        "peel_disengage": 0.60,
        "range_poke": 0.75,
        "difficulty": 0.75,
        "is_ranged": True,
        "likely_roles": ("MIDDLE",),
    },
    "viktor": {
        "physical_damage": 0.05,
        "magic_damage": 0.95,
        "durability": 0.24,
        "tank_shred": 0.65,
        "range_poke": 0.75,
        "difficulty": 0.72,
        "is_ranged": True,
        "likely_roles": ("MIDDLE",),
    },
    "ahri": {
        "physical_damage": 0.06,
        "magic_damage": 0.94,
        "durability": 0.26,
        "burst_dive": 0.72,
        "engage_cc": 0.60,
        "range_poke": 0.62,
        "difficulty": 0.55,
        "is_ranged": True,
        "likely_roles": ("MIDDLE",),
    },
}


def _infer_roles_from_tags(tags: tuple[str, ...], is_ranged: bool) -> tuple[str, ...]:
    roles: list[str] = []
    if "Marksman" in tags:
        roles.append("BOTTOM")
    if "Support" in tags:
        roles.append("UTILITY")
    if "Mage" in tags:
        roles.append("MIDDLE")
        if "Support" in tags and "UTILITY" not in roles:
            roles.append("UTILITY")
    if "Assassin" in tags:
        roles.extend(["MIDDLE", "JUNGLE"])
    if "Fighter" in tags:
        roles.extend(["TOP", "JUNGLE"])
    if "Tank" in tags:
        roles.extend(["TOP", "JUNGLE", "UTILITY"])
    if not roles:
        roles.append("BOTTOM" if is_ranged else "TOP")
    # Deduplicate preserving order
    return tuple(dict.fromkeys(roles))


def build_champion_profile_from_ddragon(champ_data: dict[str, Any]) -> ChampionProfile:
    """Build a normalized ChampionProfile from a Data Dragon champion.json entry."""
    champ_id = int(champ_data["key"])
    name = str(champ_data.get("name", f"Champion #{champ_id}"))
    tags = tuple(str(t) for t in champ_data.get("tags", ()))
    info = champ_data.get("info", {})
    stats = champ_data.get("stats", {})

    attack = float(info.get("attack", 5) or 5)
    defense = float(info.get("defense", 5) or 5)
    magic = float(info.get("magic", 5) or 5)
    difficulty = _clamp(float(info.get("difficulty", 5) or 5) / 10.0, 0.0, 1.0)

    attack_range = float(stats.get("attackrange", 175) or 175)
    is_ranged = attack_range >= 325.0
    hp = float(stats.get("hp", 580) or 580)
    armor = float(stats.get("armor", 30) or 30)

    total_offense = max(1.0, attack + magic)
    physical_damage = _clamp(attack / total_offense, 0.05, 0.95)
    magic_damage = _clamp(1.0 - physical_damage, 0.05, 0.95)

    durability = _clamp(
        0.55 * (defense / 10.0)
        + 0.25 * ((hp - 500.0) / 180.0)
        + 0.20 * ((armor - 18.0) / 26.0)
        + (0.12 if "Tank" in tags else (0.05 if "Fighter" in tags else 0.0)),
        0.12,
        0.95,
    )

    engage_cc = _clamp(
        (0.55 if "Tank" in tags else 0.20)
        + (0.18 if "Support" in tags else 0.0)
        + (0.15 if "Fighter" in tags else 0.0),
        0.10,
        0.90,
    )
    peel_disengage = _clamp(
        (0.50 if "Support" in tags else 0.15)
        + (0.25 if "Tank" in tags else 0.0)
        + (0.10 if "Mage" in tags else 0.0),
        0.10,
        0.90,
    )
    burst_dive = _clamp(
        (0.68 if "Assassin" in tags else 0.18)
        + (0.22 if "Fighter" in tags and not is_ranged else 0.0)
        + (0.12 if "Mage" in tags and magic >= 7 else 0.0),
        0.10,
        0.95,
    )
    tank_shred = _clamp(
        (0.65 if "Marksman" in tags else 0.18)
        + (0.22 if "Fighter" in tags else 0.0)
        + (0.10 if "Mage" in tags else 0.0),
        0.10,
        0.90,
    )
    range_poke = _clamp(
        (0.45 if is_ranged else 0.10)
        + (0.25 if "Mage" in tags else 0.0)
        + (0.15 if attack_range >= 550 else 0.0),
        0.05,
        0.95,
    )
    anti_ad = _clamp(
        0.35 + (0.25 if "Tank" in tags else 0.0) + max(0.0, (armor - 34.0) / 30.0),
        0.10,
        0.85,
    )
    anti_ap = _clamp(
        0.35 + (0.20 if "Tank" in tags else 0.0),
        0.10,
        0.80,
    )

    likely_roles = _infer_roles_from_tags(tags, is_ranged)

    override = SPECIALIST_OVERRIDES.get(normalize_champ_name(name))
    if override:
        physical_damage = float(override.get("physical_damage", physical_damage))
        magic_damage = float(override.get("magic_damage", magic_damage))
        durability = float(override.get("durability", durability))
        engage_cc = float(override.get("engage_cc", engage_cc))
        peel_disengage = float(override.get("peel_disengage", peel_disengage))
        burst_dive = float(override.get("burst_dive", burst_dive))
        tank_shred = float(override.get("tank_shred", tank_shred))
        range_poke = float(override.get("range_poke", range_poke))
        anti_ad = float(override.get("anti_ad", anti_ad))
        anti_ap = float(override.get("anti_ap", anti_ap))
        difficulty = float(override.get("difficulty", difficulty))
        is_ranged = bool(override.get("is_ranged", is_ranged))
        if "likely_roles" in override:
            likely_roles = tuple(override["likely_roles"])

    return ChampionProfile(
        champion_id=champ_id,
        name=name,
        tags=tags,
        physical_damage=physical_damage,
        magic_damage=magic_damage,
        durability=durability,
        engage_cc=engage_cc,
        peel_disengage=peel_disengage,
        burst_dive=burst_dive,
        tank_shred=tank_shred,
        range_poke=range_poke,
        anti_ad=anti_ad,
        anti_ap=anti_ap,
        difficulty=difficulty,
        is_ranged=is_ranged,
        likely_roles=likely_roles,
    )


def resolve_champion_profile(
    champion_id: int,
    champion_name: str,
    loaded_profiles: dict[int, ChampionProfile] | None = None,
) -> ChampionProfile:
    """Resolve a ChampionProfile from loaded Data Dragon data, overrides, or balanced default."""
    if loaded_profiles and champion_id in loaded_profiles:
        return loaded_profiles[champion_id]

    override = SPECIALIST_OVERRIDES.get(normalize_champ_name(champion_name))
    if override:
        return ChampionProfile(
            champion_id=champion_id,
            name=champion_name,
            tags=(),
            physical_damage=float(override.get("physical_damage", 0.5)),
            magic_damage=float(override.get("magic_damage", 0.5)),
            durability=float(override.get("durability", 0.4)),
            engage_cc=float(override.get("engage_cc", 0.35)),
            peel_disengage=float(override.get("peel_disengage", 0.35)),
            burst_dive=float(override.get("burst_dive", 0.35)),
            tank_shred=float(override.get("tank_shred", 0.35)),
            range_poke=float(override.get("range_poke", 0.35)),
            anti_ad=float(override.get("anti_ad", 0.35)),
            anti_ap=float(override.get("anti_ap", 0.35)),
            difficulty=float(override.get("difficulty", 0.5)),
            is_ranged=bool(override.get("is_ranged", False)),
            likely_roles=tuple(override.get("likely_roles", ())),
        )

    return ChampionProfile(
        champion_id=champion_id,
        name=champion_name,
        tags=(),
        physical_damage=0.5,
        magic_damage=0.5,
        durability=0.4,
        engage_cc=0.35,
        peel_disengage=0.35,
        burst_dive=0.35,
        tank_shred=0.35,
        range_poke=0.35,
        anti_ad=0.35,
        anti_ap=0.35,
        difficulty=0.5,
        is_ranged=False,
        likely_roles=(),
    )


def evaluate_team_composition(profiles: tuple[ChampionProfile, ...]) -> TeamCompSummary:
    """Evaluate a team's internal champion composition quality and traits."""
    if not profiles:
        return TeamCompSummary(
            ad_share=0.5,
            ap_share=0.5,
            frontline_count=0,
            squishy_count=0,
            ranged_count=0,
            avg_durability=0.4,
            engage_score=0.35,
            peel_score=0.35,
            dive_score=0.35,
            shred_score=0.35,
            poke_score=0.35,
            max_anti_ad=0.35,
            max_anti_ap=0.35,
            comp_score=0.0,
            labels=(),
        )

    n = len(profiles)
    total_phys = sum(p.physical_damage for p in profiles)
    total_mag = sum(p.magic_damage for p in profiles)
    dmg_sum = max(1e-6, total_phys + total_mag)
    ad_share = total_phys / dmg_sum
    ap_share = total_mag / dmg_sum

    frontline_count = sum(1 for p in profiles if p.durability >= 0.55)
    squishy_count = sum(1 for p in profiles if p.durability <= 0.35)
    ranged_count = sum(1 for p in profiles if p.is_ranged)
    avg_durability = sum(p.durability for p in profiles) / n

    engage_sorted = sorted((p.engage_cc for p in profiles), reverse=True)
    engage_score = sum(engage_sorted[:2]) / min(2, n)

    peel_sorted = sorted((p.peel_disengage for p in profiles), reverse=True)
    peel_score = sum(peel_sorted[:2]) / min(2, n)

    dive_sorted = sorted((p.burst_dive for p in profiles), reverse=True)
    dive_score = sum(dive_sorted[:2]) / min(2, n)

    shred_sorted = sorted((p.tank_shred for p in profiles), reverse=True)
    shred_score = sum(shred_sorted[:2]) / min(2, n)

    poke_sorted = sorted((p.range_poke for p in profiles), reverse=True)
    poke_score = sum(poke_sorted[:2]) / min(2, n)

    max_anti_ad = max(p.anti_ad for p in profiles)
    max_anti_ap = max(p.anti_ap for p in profiles)

    score = 0.0
    labels: list[str] = []

    # 1. Damage profile balance
    if 0.28 <= ad_share <= 0.72:
        score += 0.12
    elif ad_share > 0.78:
        penalty = min(0.24, (ad_share - 0.78) * 1.1)
        score -= penalty
        labels.append(f"{ad_share * 100:.0f}% AD")
    elif ap_share > 0.78:
        penalty = min(0.24, (ap_share - 0.78) * 1.1)
        score -= penalty
        labels.append(f"{ap_share * 100:.0f}% AP")

    # 2. Frontline & durability
    if frontline_count == 0:
        score -= 0.18
        labels.append("No frontline")
    elif 1 <= frontline_count <= 2:
        score += 0.10
    elif frontline_count >= 4 and shred_score < 0.55:
        score -= 0.10
        labels.append("Low-DPS tank stack")

    # 3. Engage & CC
    if engage_score >= 0.70:
        score += 0.10
        labels.append("Heavy engage")
    elif engage_score < 0.35:
        score -= 0.10
        labels.append("Low engage")

    # 4. Sustained DPS / shred
    if shred_score >= 0.65:
        score += 0.08
    elif shred_score < 0.35:
        score -= 0.10
        labels.append("Low DPS")

    # 5. Range balance
    if n >= 5:
        if ranged_count == 0:
            score -= 0.08
            labels.append("Full melee")
        elif ranged_count == 5 and frontline_count == 0:
            score -= 0.10
            labels.append("All-squishy ranged")

    if not labels and score >= 0.18:
        labels.append("Balanced comp")

    return TeamCompSummary(
        ad_share=ad_share,
        ap_share=ap_share,
        frontline_count=frontline_count,
        squishy_count=squishy_count,
        ranged_count=ranged_count,
        avg_durability=avg_durability,
        engage_score=engage_score,
        peel_score=peel_score,
        dive_score=dive_score,
        shred_score=shred_score,
        poke_score=poke_score,
        max_anti_ad=max_anti_ad,
        max_anti_ap=max_anti_ap,
        comp_score=_clamp(score, -0.65, 0.65),
        labels=tuple(labels[:3]),
    )


def _shrunk_rate(wins: int, games: int, prior: float) -> float:
    return (wins + 0.5 * prior) / (games + prior)


def _directional_draft_edge(
    team_comp: TeamCompSummary,
    enemy_comp: TeamCompSummary,
    team_profiles: tuple[ChampionProfile, ...],
    enemy_profiles: tuple[ChampionProfile, ...],
    team_label: str,
) -> tuple[float, list[tuple[float, str]]]:
    """Compute tactical counter-draft advantages of `team` into `enemy`."""
    edge = 0.0
    notes: list[tuple[float, str]] = []

    # 1. Anti-AD armor tanks vs heavy physical enemy comp
    if enemy_comp.ad_share > 0.70 and team_comp.max_anti_ad >= 0.65:
        bonus = _clamp(
            (enemy_comp.ad_share - 0.70) * 1.4 * (team_comp.max_anti_ad - 0.45),
            0.0,
            0.34,
        )
        if bonus > 0.03:
            edge += bonus
            best_armor = max(team_profiles, key=lambda p: p.anti_ad)
            notes.append(
                (
                    bonus,
                    f"{team_label} {best_armor.name} armor into {enemy_comp.ad_share * 100:.0f}% AD",
                )
            )

    # 2. Anti-AP / MR into heavy magic enemy comp
    if enemy_comp.ap_share > 0.70 and team_comp.max_anti_ap >= 0.65:
        bonus = _clamp(
            (enemy_comp.ap_share - 0.70) * 1.4 * (team_comp.max_anti_ap - 0.45),
            0.0,
            0.32,
        )
        if bonus > 0.03:
            edge += bonus
            best_mr = max(team_profiles, key=lambda p: p.anti_ap)
            notes.append(
                (
                    bonus,
                    f"{team_label} {best_mr.name} MR into {enemy_comp.ap_share * 100:.0f}% AP",
                )
            )

    # 3. Tank shred into enemy frontline
    if enemy_comp.avg_durability >= 0.45 and team_comp.shred_score >= 0.65:
        bonus = _clamp(
            (enemy_comp.avg_durability - 0.42) * 1.1 * (team_comp.shred_score - 0.45),
            0.0,
            0.26,
        )
        if bonus > 0.03:
            edge += bonus
            shredder = max(team_profiles, key=lambda p: p.tank_shred)
            notes.append((bonus, f"{team_label} {shredder.name} tank-shred vs frontline"))

    # 4. Dive / assassins into squishy low-peel enemy backline
    if enemy_comp.squishy_count >= 3 and team_comp.dive_score >= 0.68:
        peel_mitigation = _clamp(1.15 - enemy_comp.peel_score, 0.25, 1.0)
        bonus = _clamp(
            0.07 * (enemy_comp.squishy_count - 2) * (team_comp.dive_score - 0.45) * peel_mitigation * 2.2,
            0.0,
            0.26,
        )
        if bonus > 0.03:
            edge += bonus
            diver = max(team_profiles, key=lambda p: p.burst_dive)
            notes.append((bonus, f"{team_label} {diver.name} dive threat vs squishies"))

    # 5. Peel / disengage neutralizing enemy dive
    if enemy_comp.dive_score >= 0.68 and team_comp.peel_score >= 0.72:
        bonus = _clamp(
            (enemy_comp.dive_score - 0.55) * (team_comp.peel_score - 0.55) * 1.4,
            0.0,
            0.22,
        )
        if bonus > 0.03:
            edge += bonus
            peeler = max(team_profiles, key=lambda p: p.peel_disengage)
            notes.append((bonus, f"{team_label} {peeler.name} peel counters enemy dive"))

    # 6. Hard engage into poke-heavy enemy comp
    if enemy_comp.poke_score >= 0.68 and team_comp.engage_score >= 0.72:
        bonus = _clamp(
            (enemy_comp.poke_score - 0.55) * (team_comp.engage_score - 0.55) * 1.2,
            0.0,
            0.20,
        )
        if bonus > 0.03:
            edge += bonus
            engager = max(team_profiles, key=lambda p: p.engage_cc)
            notes.append((bonus, f"{team_label} {engager.name} hard engage vs poke"))

    return edge, notes


def _empirical_draft_bonus(
    blue_profiles: tuple[ChampionProfile, ...],
    red_profiles: tuple[ChampionProfile, ...],
    empirical: EmpiricalChampionStats | None,
) -> float:
    if empirical is None:
        return 0.0

    # 1. Individual patch champion winrates (shrunk with prior=30)
    def _team_champ_wr(profiles: tuple[ChampionProfile, ...]) -> float:
        vals: list[float] = []
        for p in profiles:
            rec = empirical.champ_records.get(p.champion_id)
            if rec and rec[0] > 0:
                vals.append(_shrunk_rate(rec[1], rec[0], prior=30.0) - 0.5)
            else:
                vals.append(0.0)
        return sum(vals) / len(vals) if vals else 0.0

    wr_diff = _team_champ_wr(blue_profiles) - _team_champ_wr(red_profiles)

    # 2. Cross-team champion vs champion empirical matchups (prior=20)
    vs_deltas: list[float] = []
    for bp in blue_profiles:
        for rp in red_profiles:
            rec = empirical.vs_records.get((bp.champion_id, rp.champion_id))
            if rec and rec[0] > 0:
                vs_deltas.append(_shrunk_rate(rec[1], rec[0], prior=20.0) - 0.5)
    vs_bonus = (sum(vs_deltas) / len(vs_deltas)) if vs_deltas else 0.0

    # 3. Ally champion-with-champion synergy (prior=20)
    def _ally_synergy(profiles: tuple[ChampionProfile, ...]) -> float:
        deltas: list[float] = []
        for idx, p1 in enumerate(profiles):
            for p2 in profiles[idx + 1 :]:
                key = (min(p1.champion_id, p2.champion_id), max(p1.champion_id, p2.champion_id))
                rec = empirical.with_records.get(key)
                if rec and rec[0] > 0:
                    deltas.append(_shrunk_rate(rec[1], rec[0], prior=20.0) - 0.5)
        return (sum(deltas) / len(deltas)) if deltas else 0.0

    with_diff = _ally_synergy(blue_profiles) - _ally_synergy(red_profiles)

    return _clamp(wr_diff * 2.0 + vs_bonus * 2.5 + with_diff * 1.5, -0.22, 0.22)


def evaluate_draft_matchup(
    blue_comp: TeamCompSummary,
    red_comp: TeamCompSummary,
    blue_profiles: tuple[ChampionProfile, ...],
    red_profiles: tuple[ChampionProfile, ...],
    empirical: EmpiricalChampionStats | None = None,
) -> tuple[float, tuple[str, ...]]:
    """Evaluate strictly anti-symmetric cross-team champion matchup score (Blue - Red)."""
    blue_edge, blue_notes = _directional_draft_edge(
        blue_comp, red_comp, blue_profiles, red_profiles, "Blue"
    )
    red_edge, red_notes = _directional_draft_edge(
        red_comp, blue_comp, red_profiles, blue_profiles, "Red"
    )
    empirical_bonus = _empirical_draft_bonus(blue_profiles, red_profiles, empirical)

    net_score = _clamp((blue_edge - red_edge) + empirical_bonus, -0.85, 0.85)
    ranked_notes = sorted(blue_notes + red_notes, key=lambda item: item[0], reverse=True)
    top_notes = tuple(note for _, note in ranked_notes[:3])
    return net_score, top_notes
