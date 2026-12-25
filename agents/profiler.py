"""Profiler Agent. Validate inputs, derive profiles and prepare prompts."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .advisor import DIET_MARKER, EXERCISE_MARKER, prompt_template
from .knowledge import (
    GOUT_RULE_ID,
    DIABETES_CONDITION_NAMES,
    EvidenceRepository,
    gout_guideline_text,
    load_json_file,
    normalize_condition_name,
)

USER_ID = re.compile(r"user[0-9]+", re.IGNORECASE | re.ASCII)
REQUIRED_TOP_LEVEL_FIELDS = (
    "basic_info",
    "physical_activity",
    "food_allergy",
    "health_status",
)
REQUIRED_BASIC_INFO_FIELDS = ("age_years", "sex", "height_cm", "weight_kg")
REQUIRED_PHYSICAL_ACTIVITY_FIELDS = ("labor_intensity",)
REQUIRED_FOOD_ALLERGY_FIELDS = ("has_food_allergy", "allergy_foods")
SUPPORTED_SEX_VALUES = {"female", "male"}
SUPPORTED_LABOR_INTENSITIES = {"light", "moderate", "heavy"}


class InputDataError(ValueError):
    """The user input does not satisfy the canonical input contract."""


def validate_user_data(user_data: dict[str, Any], evidence: EvidenceRepository) -> list[str]:
    """Validate the input and return its ordered condition IDs without rewriting prompt text."""
    root = _require_object(user_data, "root")
    _require_fields(root, REQUIRED_TOP_LEVEL_FIELDS, "root")
    _validate_basic_info(root["basic_info"])
    _validate_physical_activity(root["physical_activity"])
    _validate_food_allergy(root["food_allergy"])
    return conditions_from_user_data(root, evidence)


def calculate_bmi(user_data: dict[str, Any]) -> float:
    basic = user_data["basic_info"]
    height_m = float(basic["height_cm"]) / 100
    return round(float(basic["weight_kg"]) / (height_m * height_m), 2)


def _population_profile(bmi: float, conditions: list[str]) -> str:
    if bmi >= 28.0 and not DIABETES_CONDITION_NAMES.isdisjoint(conditions):
        return "diabetes_bmi_gte_28"
    return "healthy_bmi_gte_28" if bmi >= 28.0 else "healthy_bmi_lt_28"


def _validate_basic_info(value: Any) -> None:
    basic_info = _require_object(value, "basic_info")
    _require_fields(basic_info, REQUIRED_BASIC_INFO_FIELDS, "basic_info")

    age = basic_info["age_years"]
    if isinstance(age, bool) or not isinstance(age, int) or not 18 < age < 80:
        raise InputDataError("basic_info.age_years must be an integer greater than 18 and less than 80.")
    if basic_info["sex"] not in SUPPORTED_SEX_VALUES:
        allowed = ", ".join(sorted(SUPPORTED_SEX_VALUES))
        raise InputDataError(f"basic_info.sex must be one of: {allowed}")
    for field_name in ("height_cm", "weight_kg"):
        field_value = basic_info[field_name]
        if (
            isinstance(field_value, bool)
            or not isinstance(field_value, (int, float))
            or not math.isfinite(field_value)
            or field_value <= 0
        ):
            raise InputDataError(f"basic_info.{field_name} must be a finite positive number.")


def _validate_physical_activity(value: Any) -> None:
    physical_activity = _require_object(value, "physical_activity")
    _require_fields(
        physical_activity,
        REQUIRED_PHYSICAL_ACTIVITY_FIELDS,
        "physical_activity",
    )
    labor_intensity = physical_activity["labor_intensity"]
    if labor_intensity not in SUPPORTED_LABOR_INTENSITIES:
        allowed = ", ".join(sorted(SUPPORTED_LABOR_INTENSITIES))
        raise InputDataError(f"physical_activity.labor_intensity must be one of: {allowed}")


def _validate_food_allergy(value: Any) -> None:
    food_allergy = _require_object(value, "food_allergy")
    _require_fields(food_allergy, REQUIRED_FOOD_ALLERGY_FIELDS, "food_allergy")
    has_food_allergy = food_allergy["has_food_allergy"]
    allergy_foods = food_allergy["allergy_foods"]
    if not isinstance(has_food_allergy, bool):
        raise InputDataError("food_allergy.has_food_allergy must be a boolean.")
    if not isinstance(allergy_foods, list) or not all(
        isinstance(item, str) and item.strip() for item in allergy_foods
    ):
        raise InputDataError("food_allergy.allergy_foods must be an array of non-empty strings.")
    if has_food_allergy != bool(allergy_foods):
        raise InputDataError(
            "food_allergy.has_food_allergy must be true exactly when allergy_foods is non-empty."
        )


def conditions_from_user_data(user: dict[str, Any], evidence: EvidenceRepository) -> list[str]:
    health_status = _require_object(user["health_status"], "health_status")
    keys = set(health_status)
    if keys == {"healthy"}:
        if health_status["healthy"] is not True:
            raise InputDataError("health_status.healthy must be true when used.")
        return []
    if keys != {"conditions"}:
        raise InputDataError(
            "health_status must contain exactly {'healthy': true} or exactly {'conditions': [...]}."
        )

    conditions = health_status["conditions"]
    if not isinstance(conditions, list) or not conditions:
        raise InputDataError(
            "health_status.conditions must be a non-empty array of disease-name strings."
        )

    ids = []
    for index, condition in enumerate(conditions):
        label = f"{user['user_id']}.health_status.conditions[{index}]"
        if not isinstance(condition, str) or not condition.strip():
            raise InputDataError(f"{label} must be a non-empty disease-name string.")
        name = normalize_condition_name(condition)
        if name not in evidence.supported_conditions:
            allowed = ", ".join(sorted(evidence.supported_conditions))
            raise InputDataError(f"{label} has unsupported condition {condition!r}. Choose from {allowed}.")
        if name in ids:
            raise InputDataError(f"{label} duplicates condition {name!r}.")
        ids.append(name)
    return ids


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InputDataError(f"{label} must be an object.")
    return value


def _require_fields(
    data: dict[str, Any],
    required_fields: tuple[str, ...],
    parent_name: str,
) -> None:
    missing = [field for field in required_fields if field not in data]
    if missing:
        raise InputDataError(
            f"Missing required field(s): {parent_name}.{', '.join(missing)}"
        )


def load_user_input(file_path: str | Path) -> Any:
    """Read a standardized user input JSON file."""

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Input path is not a file: {path}")

    try:
        return load_json_file(path)
    except UnicodeDecodeError as exc:
        raise InputDataError(f"Input file must be readable as UTF-8: {path}") from exc
    except json.JSONDecodeError as exc:
        raise InputDataError(
            f"JSON parse failed: {path}, near line {exc.lineno}, column {exc.colno}."
        ) from exc


def prepare_users(raw_data: Any, evidence: EvidenceRepository) -> list[UserContext]:
    """Validate one profile or a batch and preserve explicit userN identifiers."""
    records = [raw_data] if isinstance(raw_data, dict) else raw_data
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise InputDataError("input JSON must be one object or an array of objects.")

    reserved = set()
    for record in records:
        if "user_id" not in record:
            continue
        name = record["user_id"]
        if not isinstance(name, str) or not USER_ID.fullmatch(name):
            raise InputDataError("user_id must be 'user' followed by digits, e.g. user1.")
        if name.lower() in reserved:
            raise InputDataError(f"Duplicate user ID: {name}")
        reserved.add(name.lower())

    users = []
    next_index = 1
    for record in records:
        if "user_id" in record:
            next_index = max(next_index, int(record["user_id"][4:]) + 1)
        else:
            while f"user{next_index}" in reserved:
                next_index += 1
            record = dict(record, user_id=f"user{next_index}")
            next_index += 1
        users.append(UserContext(record, evidence))
    return users


def summarize_food_allergy(user_data: dict[str, Any]) -> str:
    foods = user_data["food_allergy"]["allergy_foods"]
    return "food allergy: " + ", ".join(foods) if foods else "none"


def build_user_summary(user_data: dict[str, Any], evidence: EvidenceRepository) -> dict[str, Any]:
    conditions = validate_user_data(user_data, evidence)
    basic_info = user_data["basic_info"]
    bmi = calculate_bmi(user_data)
    return {
        "user_id": user_data["user_id"],
        "age_years": basic_info["age_years"],
        "sex": basic_info["sex"],
        "labor_intensity": user_data["physical_activity"]["labor_intensity"],
        "food_allergy": summarize_food_allergy(user_data),
        "health_status": "; ".join(user_data["health_status"]["conditions"]) if conditions else "healthy",
        "conditions": conditions,
        "is_healthy": not conditions,
        "population_profile_id": _population_profile(bmi, conditions),
        "height_cm": basic_info["height_cm"],
        "weight_kg": basic_info["weight_kg"],
        "bmi": bmi,
    }


class UserContext:
    """One validated record and its derived values, shared by both plans and all revisions."""

    def __init__(self, data: dict[str, Any], evidence: EvidenceRepository):
        fields = ("user_id", *REQUIRED_TOP_LEVEL_FIELDS, "user_feedback")
        self.data = {key: data[key] for key in fields if key in data}
        self.evidence = evidence
        self.summary = build_user_summary(self.data, evidence)
        self.fields = (
            "- Age: {age_years} years\n"
            "- Sex: {sex}\n"
            "- Height: {height_cm} cm\n"
            "- Weight: {weight_kg} kg\n"
            "- Physical labor intensity: {labor_intensity}\n"
            "- Allergy information: {food_allergy}\n"
            "- Health status: {health_status}"
        ).format(**self.summary)
        if "user_feedback" in self.data:
            feedback = self.data["user_feedback"]
            if not isinstance(feedback, str) or not feedback.strip():
                raise InputDataError("user_feedback must be a non-empty string.")
            self.fields += f"\n\nUser feedback:\n{feedback.strip()}"
        self.metrics = {
            "population_rule_key": self.summary["population_profile_id"],
            "labor_intensity": self.summary["labor_intensity"],
        }
        self.score_context = {**self.metrics, "sex": self.summary["sex"]}


EMPTY_LINE = "- none"
METRIC_DISPLAY_NAMES = {
    "carbohydrate_energy_ratio_percent": "carbohydrate",
    "protein_energy_ratio_percent": "protein",
    "fat_energy_ratio_percent": "fat",
}


def build_base_prompt(fields: str) -> str:
    return prompt_template("base")["body"].format(
        user_fields=fields, diet_marker=DIET_MARKER, exercise_marker=EXERCISE_MARKER,
    )


def build_lifestyle_prompt(fields: str, guidelines: dict[str, Any]) -> str:
    template = prompt_template("lifestyle")
    return template["body"].format(
        user_fields=fields,
        diet_marker=DIET_MARKER,
        exercise_marker=EXERCISE_MARKER,
        dietary_lines=_constraint_lines(guidelines["dietary_constraints"], "dietary"),
        red_line_lines=_constraint_lines(guidelines["red_line_constraints"], "red-line"),
        exercise_lines=_constraint_lines(guidelines["exercise_constraints"], "exercise"),
        diet_output_requirements=template["diet_output_requirements"],
        exercise_output_requirements=template["exercise_output_requirements"],
    )


def _constraint_lines(items: list[dict], kind: str) -> str:
    lines = []
    for item in items:
        label = item.get("display_name") or item.get("metric_key")
        if not isinstance(label, str) or not label.strip():
            raise InputDataError(f"Missing {kind} guideline name.")
        try:
            condition = _format_constraint_condition(item)
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise InputDataError(f"Invalid {kind} guideline '{label}': {exc}") from exc
        lines.append(f"- {label}: {condition}")
    return "\n".join(lines) if lines else EMPTY_LINE


def _number(value: Any) -> int | float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite numeric threshold.")
    return value


def _range_text(bounds: dict) -> str:
    low, high = _number(bounds["min_value"]), _number(bounds["max_value"])
    if low > high:
        raise ValueError("min_value exceeds max_value.")
    return f"{low} - {high}"


def _format_constraint_condition(item: dict, default_unit: str = "") -> str:
    op = item["operator"]
    unit = item.get("unit", default_unit).strip()
    if op == "boolean_equals":
        if not isinstance(item["target_value"], bool):
            raise ValueError("boolean_equals requires a boolean target_value.")
        if item.get("id") == GOUT_RULE_ID:
            return gout_guideline_text()
        return str(item["target_value"]).lower()
    if op == "enum_equals":
        value = item["target_value"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("enum_equals requires a non-empty target_value.")
        return value
    if op == "condition_all":
        parts = [
            f"{child['metric_key']} {_format_constraint_condition(child, unit)}"
            for child in item["condition_all"]
        ]
        if not parts:
            raise ValueError("Empty condition_all.")
        return "; ".join(parts)
    if op in ("one_of", "must_mention"):
        prefix, field = {
            "one_of": ("one of", "allowed_values"),
            "must_mention": ("explicitly mentions", "required_concepts"),
        }[op]
        values = item[field]
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
            raise ValueError(f"{field} requires a non-empty list of strings.")
        return f"{prefix} {', '.join(values)}"

    if op in ("=", ">=", "<=", "<", ">"):
        text = f"{op} {_number(item['target_value'])}"
    elif op == "between":
        text = _range_text(item)
    elif op == "sex_specific_min":
        text = "; ".join(f"{sex} >= {_number(value)}" for sex, value in item["target_values"].items())
    elif op == "multi_between":
        text = "; ".join(
            f"{METRIC_DISPLAY_NAMES.get(key, key)} {_range_text(bounds)}"
            for key, bounds in item["target_ranges"].items()
        )
    elif op == "contextual_between":
        text = "; ".join(
            f"{sex} {activity} labor intensity {_range_text(bounds)}"
            for sex, ranges in item["target_ranges"].items() for activity, bounds in ranges.items()
        )
    else:
        raise ValueError(f"Unsupported guideline operator: {op!r}")
    if not text:
        raise ValueError(f"Empty {op} targets.")
    return f"{text} {unit}".strip()
