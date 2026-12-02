"""Tests for camel.champions."""

from __future__ import annotations

import pytest

from camel.champions import (
    build_champion_profile_from_ddragon,
    evaluate_draft_matchup,
    evaluate_team_composition,
    normalize_champ_name,
    resolve_champion_profile,
)


def _ddragon_entry(key: int, name: str, tags: list[str], attack=5, defense=5, magic=5, diff=5, rng=150):
    return {
        "key": str(key),
        "name": name,
        "tags": tags,
        "info": {"attack": attack, "defense": defense, "magic": magic, "difficulty": diff},
        "stats": {"attackrange": rng, "hp": 600, "armor": 34},
    }


def test_normalize_and_ddragon_override_merge() -> None:
    assert normalize_champ_name("K'Sante") == "ksante"
    assert normalize_champ_name("Dr. Mundo") == "drmundo"

    akshan = build_champion_profile_from_ddragon(
        _ddragon_entry(166, "Akshan", ["Marksman", "Assassin"], attack=9, defense=3, magic=1, diff=7, rng=500)
    )
    assert akshan.champion_id == 166
    assert akshan.physical_damage == pytest.approx(0.90)
    assert akshan.is_ranged is True
    assert "MIDDLE" in akshan.likely_roles

    # Unknown future champion falls back gracefully
    future = resolve_champion_profile(9999, "FutureChamp", None)
    assert future.champion_id == 9999
    assert future.physical_damage == pytest.approx(0.5)


def test_balanced_comp_beats_all_ad_no_frontline_comp() -> None:
    balanced = (
        resolve_champion_profile(516, "Ornn"),
        resolve_champion_profile(64, "Lee Sin"),
        resolve_champion_profile(61, "Orianna"),
        resolve_champion_profile(222, "Jinx"),
        resolve_champion_profile(111, "Nautilus"),
    )
    all_ad_squishy = (
        resolve_champion_profile(166, "Akshan"),
        resolve_champion_profile(107, "Rengar"),
        resolve_champion_profile(238, "Zed"),
        resolve_champion_profile(119, "Draven"),
        resolve_champion_profile(555, "Pyke"),
    )

    bal_summary = evaluate_team_composition(balanced)
    bad_summary = evaluate_team_composition(all_ad_squishy)

    assert bal_summary.comp_score > bad_summary.comp_score
    assert bal_summary.frontline_count >= 2
    assert bad_summary.frontline_count == 0
    assert any("AD" in lbl for lbl in bad_summary.labels)
    assert "No frontline" in bad_summary.labels


def test_draft_matchups_and_exact_anti_symmetry() -> None:
    armor_anti_ad = (
        resolve_champion_profile(54, "Malphite"),
        resolve_champion_profile(33, "Rammus"),
        resolve_champion_profile(61, "Orianna"),
        resolve_champion_profile(110, "Varus"),
        resolve_champion_profile(201, "Braum"),
    )
    full_ad_dive = (
        resolve_champion_profile(166, "Akshan"),
        resolve_champion_profile(121, "Kha'Zix"),
        resolve_champion_profile(238, "Zed"),
        resolve_champion_profile(119, "Draven"),
        resolve_champion_profile(91, "Talon"),
    )

    c_armor = evaluate_team_composition(armor_anti_ad)
    c_ad = evaluate_team_composition(full_ad_dive)

    score_ab, notes_ab = evaluate_draft_matchup(c_armor, c_ad, armor_anti_ad, full_ad_dive)
    score_ba, _ = evaluate_draft_matchup(c_ad, c_armor, full_ad_dive, armor_anti_ad)

    assert score_ab > 0.25
    assert score_ab == pytest.approx(-score_ba, abs=1e-9)
    assert any("armor" in n.lower() or "peel" in n.lower() for n in notes_ab)


def test_tank_shred_counters_tank_stack_and_peel_neutralizes_dive() -> None:
    tank_stack = (
        resolve_champion_profile(516, "Ornn"),
        resolve_champion_profile(113, "Sejuani"),
        resolve_champion_profile(3, "Galio"),
        resolve_champion_profile(81, "Ezreal"),
        resolve_champion_profile(12, "Alistar"),
    )
    shred_comp = (
        resolve_champion_profile(114, "Fiora"),
        resolve_champion_profile(63, "Brand"),
        resolve_champion_profile(134, "Syndra"),
        resolve_champion_profile(67, "Vayne"),
        resolve_champion_profile(40, "Janna"),
    )
    c_tanks = evaluate_team_composition(tank_stack)
    c_shred = evaluate_team_composition(shred_comp)
    score, notes = evaluate_draft_matchup(c_shred, c_tanks, shred_comp, tank_stack)
    assert score > 0.05
    assert any("tank-shred" in n.lower() for n in notes)

    squishy_no_peel = (
        resolve_champion_profile(126, "Jayce"),
        resolve_champion_profile(76, "Nidalee"),
        resolve_champion_profile(101, "Xerath"),
        resolve_champion_profile(222, "Jinx"),
        resolve_champion_profile(99, "Lux"),
    )
    squishy_with_peel = (
        resolve_champion_profile(126, "Jayce"),
        resolve_champion_profile(76, "Nidalee"),
        resolve_champion_profile(101, "Xerath"),
        resolve_champion_profile(222, "Jinx"),
        resolve_champion_profile(40, "Janna"),
    )
    dive_comp = (
        resolve_champion_profile(164, "Camille"),
        resolve_champion_profile(107, "Rengar"),
        resolve_champion_profile(238, "Zed"),
        resolve_champion_profile(81, "Ezreal"),
        resolve_champion_profile(89, "Leona"),
    )
    edge_no_peel, _ = evaluate_draft_matchup(
        evaluate_team_composition(dive_comp),
        evaluate_team_composition(squishy_no_peel),
        dive_comp,
        squishy_no_peel,
    )
    edge_with_peel, _ = evaluate_draft_matchup(
        evaluate_team_composition(dive_comp),
        evaluate_team_composition(squishy_with_peel),
        dive_comp,
        squishy_with_peel,
    )
    assert edge_no_peel > edge_with_peel
