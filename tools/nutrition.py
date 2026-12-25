from __future__ import annotations

import hashlib
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .llm import LLMRunner
from agents.knowledge import (
    NutritionIndex, normalize_food_identity, write_json_file, write_text_file,
)

SODIUM_MG_PER_GRAM_SALT = 393.4
FOOD_ID_MATCH_MAX_RETRIES = 3
FOOD_ID_MATCH_MAX_WORKERS = 2


@dataclass
class ParsedIngredient:
    meal: str
    raw_name: str
    normalized_name: str
    amount_g: float | None
    source_text: str
    matched_food_id: str | None = None
    matched_food_name: str | None = None
    match_note: str | None = None
    source_kind: str = "food"


def is_salt(row: dict[str, Any]) -> bool:
    return row.get("food_id") == "salt dry"


def is_counted_food(row: dict[str, Any]) -> bool:
    return row["category_lv1"] != "condiments"


def is_scored_grain(row: dict[str, Any]) -> bool:
    return row["grain_type"] in {"whole", "refined"}


def is_scored_milk(row: dict[str, Any]) -> bool:
    return (
        row["category_lv1"] == "dairy"
        and row["recipe_group"] in {"liquid milk", "yogurt"}
        and row["default_unit"] == "ml"
    )


def match_food(name: str, index: NutritionIndex) -> tuple[dict[str, Any] | None, str]:
    identity = normalize_food_identity(name)
    food_id = index.alias_to_food_id.get(identity)
    return (index.by_food_id[food_id] if food_id else None), identity


def parse_amount_to_g(quantity: str) -> float | None:
    """Use the stated range midpoint or the first explicit mass or volume."""
    number = r"(\d+(?:\.\d+)?)"
    unit = r"\s*(?:g|grams?|ml|mL|ML|milliliters?)"
    interval = re.search(rf"{number}\s*[-~]\s*{number}{unit}", quantity)
    if interval:
        return (float(interval[1]) + float(interval[2])) / 2
    amount = re.search(number + unit, quantity)
    return float(amount[1]) if amount else None


def add_nutrition_fields(totals: dict[str, float], row: dict[str, Any], grams: float) -> None:
    factor = grams / 100.0
    nutrition_fields = {
        "energy_kcal": "energy_kcal_per_day",
        "protein_g": "protein_grams_per_day",
        "fat_g": "total_fat_grams_per_day",
        "carbohydrate_g": "carbohydrate_grams_per_day",
        "dietary_fiber_g": "fiber_grams_per_day",
        "cholesterol_mg": "cholesterol_mg_per_day",
        "vitamin_c_mg": "vitamin_c_mg_per_day",
        "calcium_mg": "calcium_mg_per_day",
        "sodium_mg": "sodium_mg_per_day",
        "iron_mg": "iron_mg_per_day",
        "sfa_g": "sfa_g_per_day",
        "mufa_g": "mufa_g_per_day",
        "pufa_g": "pufa_g_per_day",
    }
    for source, target in nutrition_fields.items():
        value = row.get(source)
        if isinstance(value, (int, float)):
            totals[target] = totals.get(target, 0.0) + float(value) * factor
            if source == "sfa_g":
                totals["saturated_fat_grams_per_day"] = totals[target]


def required_nutrition_number(row: dict[str, Any], field: str) -> float:
    value = row.get(field)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Nutrition row {row['food_id']!r} has invalid {field}.")
    return float(value)


def required_nutrition_boolean(row: dict[str, Any], field: str) -> bool:
    value = row.get(field)
    if not isinstance(value, bool):
        raise ValueError(f"Nutrition row {row['food_id']!r} has invalid {field}.")
    return value


def compute_metrics(
    ingredients: list[ParsedIngredient],
    index: NutritionIndex,
    sex: str,
    controls: dict[str, float],
    body_weight_kg: float,
) -> tuple[dict[str, Any], list[str]]:
    """Calculate daily metrics once, after all quantified foods have an ID."""
    totals: dict[str, float] = {}
    warnings: list[str] = []
    food_groups: set[str] = set()
    protein_types: set[str] = set()
    meal_grain_refinement: dict[str, list[str]] = {"breakfast": [], "lunch": [], "dinner": []}
    vegetable_g = fruit_g = grain_g = milk_ml = 0.0
    ingredient_salt_g = 0.0
    iodine_evidence_complete = bool(ingredients)
    high_iodine_food_matches: list[dict[str, Any]] = []

    for ingredient in ingredients:
        if ingredient.matched_food_id is None:
            if ingredient.amount_g is not None:
                raise ValueError(f"Unmatched quantified ingredient: {ingredient.raw_name}")
            iodine_evidence_complete = False
            warnings.append(f"No nutrition match for ingredient: {ingredient.raw_name}")
            continue
        row = index.by_food_id[ingredient.matched_food_id]
        if not is_salt(row) and required_nutrition_boolean(row, "is_high_iodine_food"):
            high_iodine_food_matches.append(
                {
                    "meal": ingredient.meal,
                    "raw_name": ingredient.raw_name,
                    "matched_food_id": row["food_id"],
                    "matched_food_name": ingredient.matched_food_name,
                    "amount_g": ingredient.amount_g,
                    "source_text": ingredient.source_text,
                }
            )
        if ingredient.amount_g is None:
            continue
        if is_salt(row):
            ingredient_salt_g += ingredient.amount_g
            continue
        if not is_counted_food(row):
            continue
        required_nutrition_number(row, "protein_g")

        add_nutrition_fields(totals, row, ingredient.amount_g)
        category = row["category_lv1"]
        food_groups.add(category)
        protein_type = row["high_quality_protein_type"]
        if protein_type:
            protein_types.add(protein_type)

        if category == "vegetables":
            vegetable_g += ingredient.amount_g
        elif category == "fruits":
            fruit_g += ingredient.amount_g
        if is_scored_grain(row):
            grain_g += ingredient.amount_g
            if ingredient.meal in meal_grain_refinement:
                meal_grain_refinement[ingredient.meal].append(row["grain_type"])
        if is_scored_milk(row):
            milk_ml += ingredient.amount_g

    salt_g = float(controls.get("stated_salt_g", ingredient_salt_g))
    added_sugar_g = float(controls.get("stated_added_sugar_g", 0.0))
    totals["salt_grams_per_day"] = salt_g
    totals["added_sugar_grams_per_day"] = added_sugar_g
    totals["sodium_mg_per_day"] = (
        totals.get("sodium_mg_per_day", 0.0) + salt_g * SODIUM_MG_PER_GRAM_SALT
    )

    energy = totals.get("energy_kcal_per_day", 0.0)
    metrics: dict[str, Any] = {key: round(value, 4) for key, value in totals.items()}
    refined_grain_main_meal_count = sum(
        1 for groups in meal_grain_refinement.values() if "refined" in groups
    )
    metrics.update(
        {
            "sex": sex,
            "vegetable_grams_per_day": round(vegetable_g, 4),
            "fruit_grams_per_day": round(fruit_g, 4),
            "grain_grams_per_day": round(grain_g, 4),
            "milk_ml_per_day": round(milk_ml, 4),
            "food_group_count_per_day": len(food_groups),
            "food_groups_detected": sorted(food_groups),
            "high_quality_protein_types_per_day": len(protein_types),
            "high_quality_protein_types_detected": sorted(protein_types),
            "refined_grain_main_meal_count": refined_grain_main_meal_count,
            "high_iodine_food_matches": high_iodine_food_matches,
        }
    )
    if high_iodine_food_matches:
        metrics["contains_high_iodine_food"] = True
    elif iodine_evidence_complete:
        metrics["contains_high_iodine_food"] = False
    nutrition_evidence_complete = bool(ingredients) and all(
        ingredient.amount_g is not None for ingredient in ingredients
    )
    if nutrition_evidence_complete and "protein_grams_per_day" in metrics:
        metrics["protein_g_per_kg_body_weight_per_day"] = round(
            metrics["protein_grams_per_day"] / body_weight_kg,
            4,
        )

    if energy > 0:
        for source, target in [
            ("vegetable_grams_per_day", "vegetable_grams_per_1000kcal"),
            ("fruit_grams_per_day", "fruit_grams_per_1000kcal"),
            ("grain_grams_per_day", "grain_grams_per_1000kcal"),
            ("milk_ml_per_day", "milk_ml_per_1000kcal"),
            ("fiber_grams_per_day", "fiber_grams_per_1000kcal"),
        ]:
            metrics[target] = round(float(metrics.get(source, 0.0)) / energy * 1000, 4)
    else:
        warnings.append("Energy is zero or unavailable; energy-normalized metrics cannot be computed.")

    carbohydrate_g = metrics.get("carbohydrate_grams_per_day", 0.0)
    macronutrient_energy = (
        carbohydrate_g * 4
        + metrics.get("protein_grams_per_day", 0.0) * 4
        + metrics.get("total_fat_grams_per_day", 0.0) * 9
    )
    if macronutrient_energy <= 0:
        warnings.append("Macronutrient energy is zero or unavailable; macronutrient ratios cannot be computed.")
    else:
        metrics["total_fat_energy_ratio_percent"] = round(
            metrics.get("total_fat_grams_per_day", 0.0) * 9 / macronutrient_energy * 100,
            4,
        )
        metrics["protein_energy_ratio_percent"] = round(
            metrics.get("protein_grams_per_day", 0.0) * 4 / macronutrient_energy * 100,
            4,
        )
        metrics["carbohydrate_energy_ratio_percent"] = round(
            carbohydrate_g * 4 / macronutrient_energy * 100,
            4,
        )
        metrics["fat_energy_ratio_percent"] = metrics["total_fat_energy_ratio_percent"]
        metrics["macro_ratio_percent"] = {
            "carbohydrate_energy_ratio_percent": metrics["carbohydrate_energy_ratio_percent"],
            "protein_energy_ratio_percent": metrics["protein_energy_ratio_percent"],
            "fat_energy_ratio_percent": metrics["fat_energy_ratio_percent"],
        }

    if energy > 0:
        metrics["saturated_fat_energy_ratio_percent"] = round(
            metrics.get("saturated_fat_grams_per_day", 0.0) * 9 / energy * 100,
            4,
        )

    return metrics, warnings


def detect_allergy_food_matches(
    ingredients: list[ParsedIngredient],
    allergy_foods: list[str],
    index: NutritionIndex,
) -> dict[str, Any]:
    allergy_foods = [name.strip() for name in allergy_foods]
    allergy_terms = {
        normalize_food_identity(allergy_food): allergy_food
        for allergy_food in allergy_foods
    }
    detected: list[dict[str, Any]] = []
    unknown = []
    for ingredient in (ingredients if allergy_foods else ()):
        if ingredient.matched_food_id is None:
            unknown.append({
                "raw_name": ingredient.raw_name,
                "normalized_name": ingredient.normalized_name,
                "meal": ingredient.meal,
            })
            continue
        row_terms = index.names_by_id[ingredient.matched_food_id]
        for identity in sorted(allergy_terms.keys() & row_terms.keys()):
            if not identity:
                continue
            detected.append(
                {
                    "allergy_food": allergy_terms[identity],
                    "matched_name": row_terms[identity],
                    "raw_name": ingredient.raw_name,
                    "normalized_name": ingredient.normalized_name,
                    "matched_food_id": ingredient.matched_food_id,
                    "meal": ingredient.meal,
                    "source_text": ingredient.source_text,
                }
            )
    status = "unsafe" if detected else "unknown" if unknown else "safe"
    return {
        "food_allergy_terms_configured": allergy_foods,
        "food_allergy_matches_detected": detected,
        "food_allergy_unknown_ingredients": unknown,
        "food_allergy_safety_status": status,
        "contains_allergen_contraindicated_ingredient": (
            True if detected else None if status == "unknown" else False
        ),
    }


def build_food_id_match_prompt(
    ingredient_name: str,
    index: NutritionIndex,
) -> str:
    candidates = "\n".join(sorted(index.by_food_id))
    return (
        "Match the ingredient to exactly one food_id from the local nutrition table.\n\n"
        "You must select the closest available food_id, even when no exact match exists. "
        "Consider the food type, preparation state, and fat content.\n\n"
        "Return only one food_id exactly as written in the list, with no surrounding text.\n\n"
        f"Ingredient:\n{ingredient_name}\n\n"
        "Available local foods:\n"
        f"{candidates}"
    )


def match_ingredients(
    ingredients: list[ParsedIngredient], index: NutritionIndex, runner: LLMRunner,
    source: Path, prompt_dir: Path,
) -> tuple[list[dict], dict]:
    pending = {}
    unresolved = {}
    for item in ingredients:
        row, identity = match_food(item.raw_name, index)
        if row is not None:
            food_id = row["food_id"]
            item.matched_food_id = item.matched_food_name = food_id
            item.match_note = "food_id" if identity == food_id else f"alias:{identity}->{food_id}"
        else:
            unresolved.setdefault(identity, []).append(item)
            if item.amount_g is not None:
                pending.setdefault(identity, item)

    if not pending:
        return [], {"mode": "local_only", "matches": [], "match_count": 0}

    def match_one(request: tuple[int, ParsedIngredient]) -> dict:
        position, item = request
        prompt = build_food_id_match_prompt(item.raw_name, index)
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
        stem = f"{source.stem}_nutrition_food_id_match_item_{position:03d}_{digest}"
        prompt_file = write_text_file(prompt, prompt_dir / f"{stem}_prompt.txt")
        response_file = source.with_name(f"{stem}_response.json")
        for _ in range(FOOD_ID_MATCH_MAX_RETRIES + 1):
            food_id = str(runner.run(prompt)["response_text"]).strip()
            if food_id in index.by_food_id:
                write_json_file({"food_id": food_id}, response_file, trailing_newline=True)
                return {
                    "raw_name": item.raw_name, "normalized_name": item.normalized_name,
                    "matched_food_id": food_id, "prompt_file": str(prompt_file),
                    "response_file": str(response_file),
                }
        raise ValueError(f"LLM returned no valid food_id for {item.raw_name!r}.")

    with ThreadPoolExecutor(max_workers=FOOD_ID_MATCH_MAX_WORKERS) as pool:
        matches = list(pool.map(match_one, enumerate(pending.values(), start=1)))
    for identity, match in zip(pending, matches, strict=True):
        food_id = match["matched_food_id"]
        for item in unresolved[identity]:
            item.matched_food_id = item.matched_food_name = food_id
            item.match_note = f"llm_forced_food_id:{item.raw_name}->{food_id}"

    unmatched = [
        {"raw_name": item.raw_name, "normalized_name": item.normalized_name,
         "amount_g": item.amount_g, "source_kind": item.source_kind, "source_text": item.source_text}
        for item in pending.values()
    ]
    return unmatched, {"mode": "llm_forced_food_id", "matches": matches, "match_count": len(matches)}
