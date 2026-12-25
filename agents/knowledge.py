"""Evidence repository for routing, dietary and exercise guidelines, and safety criteria."""
from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from functools import cache, cached_property
from pathlib import Path
from typing import Any

from tools import KNOWLEDGE_DIR, ROOT as ROOT_DIR

GUIDELINES_DIR = KNOWLEDGE_DIR / "guidelines"
SCORING_DIR = KNOWLEDGE_DIR / "scoring"
FOODS_DIR = KNOWLEDGE_DIR / "foods"
FOOD_DASHES = str.maketrans("–—−", "---")
RESULTS_DIR = ROOT_DIR / "Results"
NUTRITION_FILE = FOODS_DIR / "composition.json"
DEFAULT_DIET_GUIDELINES_FILE = GUIDELINES_DIR / "diet.json"
DEFAULT_EXERCISE_GUIDELINES_FILE = GUIDELINES_DIR / "exercise.json"
DEFAULT_REDLINE_GUIDELINES_FILE = GUIDELINES_DIR / "safety.json"
DEFAULT_SCORING_RULES_FILE = SCORING_DIR / "diet.json"
DEFAULT_EXERCISE_SCORING_RULES_FILE = SCORING_DIR / "exercise.json"
DEFAULT_REDLINE_SCORING_RULES_FILE = SCORING_DIR / "safety.json"
GOUT_RULE_ID = "redline.gout_food_restrictions"
DIABETES_CONDITION_NAMES = {"diabetes", "type_1_diabetes", "type_2_diabetes"}
SCORING_FILES = {
    "scoring_rules_file": DEFAULT_SCORING_RULES_FILE,
    "exercise_scoring_rules_file": DEFAULT_EXERCISE_SCORING_RULES_FILE,
    "redline_scoring_rules_file": DEFAULT_REDLINE_SCORING_RULES_FILE,
}
RULE_FILES = tuple(SCORING_FILES.values())


def read_text_file(path: str | Path) -> str:
    return Path(path).read_bytes().decode("utf-8-sig")


def load_json_file(path: str | Path) -> Any:
    return json.loads(read_text_file(path))


def write_text_file(content: str, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def write_json_file(content: Any, output_path: str | Path, *, trailing_newline: bool = False) -> Path:
    text = json.dumps(content, ensure_ascii=False, indent=2)
    return write_text_file(text + ("\n" if trailing_newline else ""), output_path)


def normalize_condition_name(value: str) -> str:
    return re.sub(r"[\s_-]+", "_", value.strip().casefold())


class LifestyleInputError(ValueError):
    """Input or configuration error for lifestyle prompt generation."""


@dataclass(frozen=True)
class NutritionIndex:
    by_food_id: dict[str, dict[str, Any]]
    alias_to_food_id: dict[str, str]
    names_by_id: dict[str, dict[str, str]]


def food_label(text: str) -> str:
    return " ".join(text.split()).strip(" :,.")


def normalize_food_identity(name: str) -> str:
    return food_label(unicodedata.normalize("NFKC", name).casefold().translate(FOOD_DASHES))


def build_nutrition_index(rows: list[dict[str, Any]]) -> NutritionIndex:
    """Validate each food and share the same names for matching and allergy checks."""
    if not isinstance(rows, list):
        raise ValueError("Nutrition table must contain a JSON array.")
    by_id, aliases, names_by_id = {}, {}, {}
    for i, row in enumerate(rows):
        food_id = row.get("food_id")
        if not isinstance(food_id, str) or not food_id or "_" in food_id or food_id != normalize_food_identity(food_id):
            raise ValueError(f"Nutrition row {i} requires a normalized food_id.")
        if food_id in by_id:
            raise ValueError(f"Duplicate nutrition food_id: {food_id!r}.")
        by_id[food_id] = row
        if not isinstance(row.get("aliases"), list):
            raise ValueError(f"Nutrition row {i} requires an alias list.")
        names = {food_id: food_id}
        for name in row["aliases"]:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Invalid food name in nutrition row {i}.")
            names[normalize_food_identity(name)] = name
        for alias in names:
            if not alias:
                continue
            previous = aliases.setdefault(alias, food_id)
            if previous != food_id:
                raise ValueError(f"Food name {alias!r} maps to both {previous} and {food_id}.")
        names_by_id[food_id] = names
    return NutritionIndex(by_id, aliases, names_by_id)


def _profile_guidelines(path: Path) -> dict[str, list[dict]]:
    """Expand shared constraints once, keeping the file's order for every profile."""
    data = load_json_file(path)
    profiles = {name: [] for name in data["profiles"]}
    for rule in data["constraints"]:
        if "variants" not in rule:
            for rows in profiles.values():
                rows.append(rule)
            continue
        common = {key: value for key, value in rule.items() if key != "variants"}
        for name, rows in profiles.items():
            variant, = (v for v in rule["variants"] if name in v["profiles"])
            rows.append(common | {key: value for key, value in variant.items() if key != "profiles"})
    return profiles


def _prepare_safety_items(items: list[dict]) -> None:
    for item in items:
        scope = item.get("applies_to") if isinstance(item, dict) else None
        if not isinstance(scope, dict):
            raise LifestyleInputError("Every safety rule must define applies_to.")
        if scope.get("type") == "all_users":
            continue
        if scope.get("type") != "condition_any":
            raise LifestyleInputError(f"Unsupported safety scope: {scope.get('type')}")
        names = scope.get("conditions")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
            raise LifestyleInputError("condition_any requires a non-empty conditions array.")
        scope["conditions"] = [normalize_condition_name(n) for n in names]


def red_line_item_applies(item: dict, user_conditions: list[str] | None) -> bool:
    scope = item["applies_to"]
    if scope["type"] == "all_users":
        return True
    if user_conditions is None:
        raise LifestyleInputError("Disease-specific rules require user health_status.")
    return any(name in user_conditions for name in scope["conditions"])


def _safety_guidelines(path: Path) -> list[dict]:
    data = load_json_file(path)
    if (
        not isinstance(data, dict)
        or data.keys() - {"source", "red_line_constraints"}
        or not isinstance(data.get("red_line_constraints"), list)
    ):
        raise LifestyleInputError("Expected a shared safety file with a red_line_constraints array.")
    _prepare_safety_items(data["red_line_constraints"])
    return data["red_line_constraints"]


def scoring_system(rules: dict, system_id: str) -> dict:
    """Each scoring file defines one system."""
    system, = rules["scoring_systems"]
    if system["id"] != system_id:
        raise ValueError(f"Expected scoring system: {system_id}")
    return system


class EvidenceRepository:
    """Per-run evidence, shared by all users. Load only what the selected mode needs."""

    def __init__(self, redline_path: Path = DEFAULT_REDLINE_GUIDELINES_FILE):
        self.guideline_files = {
            "guidelines_file": DEFAULT_DIET_GUIDELINES_FILE,
            "exercise_guidelines_file": DEFAULT_EXERCISE_GUIDELINES_FILE,
            "redline_guidelines_file": redline_path,
        }

    @cached_property
    def guidelines(self):
        return (
            _profile_guidelines(self.guideline_files["guidelines_file"]),
            _profile_guidelines(self.guideline_files["exercise_guidelines_file"]),
            _safety_guidelines(self.guideline_files["redline_guidelines_file"]),
        )

    def guidelines_for_user(self, summary: dict[str, Any]) -> dict[str, Any]:
        diet, exercise, safety = self.guidelines
        profile = summary["population_profile_id"]
        return {
            "dietary_constraints": diet[profile],
            "exercise_constraints": exercise[profile],
            "red_line_constraints": [
                rule for rule in safety if red_line_item_applies(rule, summary["conditions"])
            ],
        }

    def route(self, summary: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
        """Report the sources used for this user, independent of the shared file cache."""
        stages = []
        if "lifestyle_prompt" in results:
            stages.append(("generation", self.guideline_files))
        if "base_lifestyle_validation" in results or "lifestyle_validation" in results:
            stages.append(("scoring", SCORING_FILES))
        return {
            **{key: summary[key] for key in ("user_id", "population_profile_id", "conditions", "bmi")},
            "selected_guidelines": [
                {"stage": stage, "file_name": path.name, "file_path": str(path)}
                for stage, files in stages for path in files.values()
            ],
        }

    @cached_property
    def diet_rules(self):
        return load_json_file(SCORING_FILES["scoring_rules_file"])

    @cached_property
    def exercise_rules(self):
        return load_json_file(SCORING_FILES["exercise_scoring_rules_file"])

    @cached_property
    def safety_rules(self):
        rules = load_json_file(SCORING_FILES["redline_scoring_rules_file"])
        _prepare_safety_items(scoring_system(rules, "red_line_score")["items"])
        return rules

    @cached_property
    def supported_conditions(self) -> set[str]:
        names = DIABETES_CONDITION_NAMES.copy()
        for item in scoring_system(self.safety_rules, "red_line_score")["items"]:
            scope = item["applies_to"]
            if scope["type"] == "condition_any":
                names.update(scope["conditions"])
        return names

    @cached_property
    def rules_by_id(self) -> dict[str, dict[str, Any]]:
        """Index the same quality and safety rules that the scoring functions use."""
        index = {}
        sections = (
            *scoring_system(self.diet_rules, "recipe_score")["sections"],
            *scoring_system(self.exercise_rules, "exercise_score")["sections"],
            scoring_system(self.safety_rules, "red_line_score"),
        )
        for section in sections:
            for item in section["items"]:
                key = item["id"]
                if key in index:
                    raise ValueError(f"Duplicate scoring rule ID: {key}")
                index[key] = item
        return index

    @cached_property
    def nutrition_index(self) -> NutritionIndex:
        return build_nutrition_index(load_json_file(NUTRITION_FILE))


def build_route_context_payload(summaries: list[dict], route_results: list[dict]) -> dict[str, Any]:
    users_payload = [
        {
            "user_index": index,
            "user_summary": {k: v for k, v in summary.items() if k not in ("height_cm", "weight_kg", "bmi")},
            "route_result": route,
        }
        for index, (summary, route) in enumerate(zip(summaries, route_results, strict=True), 1)
    ]

    return {
        "task_name": "guideline_route_context",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "users": users_payload,
    }


@cache
def load_gout_foods(kind: str) -> tuple[tuple[str, ...], ...]:
    path = FOODS_DIR / f"gout_{kind}.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        return tuple(tuple(row) for row in csv.reader(file))


@cache
def gout_guideline_text() -> str:
    def names(kind):
        return "; ".join(", ".join(row) for row in load_gout_foods(kind))

    return (
        "Do not include any avoided ingredient. Include limited ingredients fewer than "
        "three times in the entire daily menu, counting ingredient entries across all meals "
        "and snacks. Count each entry once even if multiple aliases match. "
        f"Avoided ingredients and aliases: {names('avoid')}. Limited ingredients and aliases: {names('limit')}."
    )


def _normalize(text):
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


@cache
def _food_pattern(kind: str) -> re.Pattern[str]:
    aliases = [re.escape(_normalize(alias)) for row in load_gout_foods(kind) for alias in row]
    return re.compile(r"\b(?:" + "|".join(aliases) + r")s?\b")


def gout_food_metrics(ingredients):
    avoid, limit = _food_pattern("avoid"), _food_pattern("limit")
    avoided, limited = [], []
    for ingredient in ingredients:
        if ingredient.amount_g == 0:
            continue
        # Exclude the mushroom phrase without suppressing a separate oyster entry.
        name = re.sub(r"\boyster mushrooms?\b", "", _normalize(ingredient.raw_name))
        match = {"meal": ingredient.meal, "raw_name": ingredient.raw_name}
        if avoid.search(name):
            avoided.append(match)
        elif limit.search(name):
            limited.append(match)
    return {
        "gout_avoided_food_matches": avoided,
        "gout_limited_food_matches": limited,
        "gout_limited_food_occurrences_per_day": len(limited),
        "gout_food_restriction_violation": bool(avoided) or len(limited) >= 3,
    }
