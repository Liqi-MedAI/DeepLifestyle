from __future__ import annotations

import math
from typing import Any

from agents.knowledge import red_line_item_applies, scoring_system


def compare_number(value: Any, condition: dict[str, Any]) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    for op, expected in condition.items():
        if op == "gte" and not (value >= expected):
            return False
        if op == "gt" and not (value > expected):
            return False
        if op == "lte" and not (value <= expected):
            return False
        if op == "lt" and not (value < expected):
            return False
        if op == "eq" and not (value == expected):
            return False
    return True


def condition_matches(condition: dict[str, Any], metrics: dict[str, Any], default_metric: str | None) -> bool:
    if condition.get("else") is True:
        return True
    if default_metric and set(condition).issubset({"gte", "gt", "lte", "lt", "eq"}):
        return compare_number(metrics.get(default_metric), condition)
    if "value" in condition:
        expected = condition["value"]
        value = metrics.get(default_metric) if default_metric else None
        if isinstance(expected, dict):
            return compare_number(value, expected)
        return value == expected
    for metric_key, expected in condition.items():
        if isinstance(expected, dict):
            if not compare_number(metrics.get(metric_key), expected):
                return False
        else:
            if metrics.get(metric_key) != expected:
                return False
    return True


def relative_deviation_to_range(value: Any, low: float, high: float) -> float:
    distance = distance_to_range(value, low, high)
    if distance == 0:
        return 0.0
    if value is None:
        return float("inf")
    reference = low if value < low else high
    return distance / reference if reference else float("inf")


def score_range_with_relative_tolerance(
    value: Any,
    low: float,
    high: float,
    bands: list[dict[str, Any]],
) -> tuple[float, dict[str, Any] | None]:
    in_range = value is not None and low <= value <= high
    deviation = relative_deviation_to_range(value, low, high)
    for band in bands:
        condition = band.get("condition", {})
        if condition.get("within_target_range") is True and in_range:
            return float(band.get("score", 0)), {**band, "relative_deviation": deviation}
        if in_range or not condition.get("outside_target_range"):
            continue
        if "relative_deviation_gt" in condition and not (deviation > float(condition["relative_deviation_gt"])):
            continue
        if "relative_deviation_lte" in condition and not (deviation <= float(condition["relative_deviation_lte"])):
            continue
        return float(band.get("score", 0)), {**band, "relative_deviation": deviation}
    return 0.0, None


def score_range_with_absolute_tolerance(
    value: Any,
    low: float,
    high: float,
    bands: list[dict[str, Any]],
) -> tuple[float, dict[str, Any] | None]:
    in_range = value is not None and low <= value <= high
    deviation = distance_to_range(value, low, high)
    for band in bands:
        condition = band.get("condition", {})
        if condition.get("within_target_range") is True and in_range:
            return float(band.get("score", 0)), {**band, "absolute_deviation_pp": deviation}
        if condition.get("outside_target_range") is True and in_range:
            continue
        if "absolute_deviation_pp_lte" in condition and deviation <= float(condition["absolute_deviation_pp_lte"]):
            return float(band.get("score", 0)), {**band, "absolute_deviation_pp": deviation}
        if "absolute_deviation_pp_gt" in condition and deviation > float(condition["absolute_deviation_pp_gt"]):
            return float(band.get("score", 0)), {**band, "absolute_deviation_pp": deviation}
    return 0.0, None


def score_from_bands(
    bands: list[dict[str, Any]],
    metrics: dict[str, Any],
    metric_key: str | None,
) -> tuple[float, dict[str, Any] | None]:
    for band in bands:
        if "condition" in band and condition_matches(band["condition"], metrics, metric_key):
            return float(band.get("score", 0)), band
        if "condition_any" in band and any(condition_matches(item, metrics, metric_key) for item in band["condition_any"]):
            return float(band.get("score", 0)), band
    return 0.0, None


def score_item(item: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    item_id = item["id"]
    metric_key = item.get("metric_key")
    scoring = item["scoring"]
    scoring_type = scoring["type"]
    status = "scored"
    value = metrics.get(metric_key)
    if "metric_keys" in item:
        value = {key: metrics.get(key) for key in item["metric_keys"]}
    if metric_key and value is None:
        status = "missing_metric"
    score = 0.0
    matched_band: dict[str, Any] | None = None

    if scoring_type == "boolean_truth_table":
        for row in scoring["truth_table"]:
            expected = row["condition"]["value"]
            if value == expected:
                score = float(row.get("score", 0))
                matched_band = row
                break
    elif scoring_type == "boolean_lookup":
        score = float(scoring["scores"].get(str(value).lower(), 0))
        matched_band = {"score": score, "condition": {"value": value}}
    elif scoring_type == "ordered_bands":
        score, matched_band = score_from_bands(scoring["bands"], metrics, metric_key)
    elif scoring_type == "sex_specific_ordered_bands":
        sex = metrics.get(scoring["sex_metric_key"])
        bands = scoring["rules"].get(sex, [])
        if not bands:
            status = "missing_sex_or_rule"
        else:
            score, matched_band = score_from_bands(bands, metrics, metric_key)
    elif scoring_type in {"range_with_relative_tolerance", "range_with_absolute_tolerance_pp"}:
        target = scoring["target_range"]
        score_range = (
            score_range_with_relative_tolerance
            if scoring_type == "range_with_relative_tolerance"
            else score_range_with_absolute_tolerance
        )
        score, matched_band = score_range(value, float(target["gte"]), float(target["lte"]), scoring["bands"])
    else:
        raise ValueError(f"Unknown scoring rule {scoring_type!r} for {item_id}")

    invalid_source_fields = [
        str(error.get("field_path"))
        for error in metrics.get("_validation_errors", [])
        if item_id in error.get("affected_score_item_ids", [])
    ]
    if invalid_source_fields:
        score = 0.0
        matched_band = None
        status = "invalid_source_value"

    return {
        "id": item_id,
        "name": item["name"],
        "metric_key": metric_key,
        "unit": item["unit"],
        "value": value,
        "max_score": item["max_score"],
        "score": score,
        "status": status,
        "raw_rule": item["raw_rule"],
        "matched_band": matched_band,
        "invalid_source_fields": invalid_source_fields,
    }


def distance_to_range(value: Any, low: float, high: float) -> float:
    if value is None:
        return float("inf")
    if low <= value <= high:
        return 0.0
    return min(abs(value - low), abs(value - high))


def _score_sections(rules: dict[str, Any], metrics: dict[str, Any], system_id: str) -> dict[str, Any]:
    """Aggregate diet or exercise items in the order declared by its scoring system."""
    system = scoring_system(rules, system_id)
    sections = []
    for section in system["sections"]:
        items = [score_item(item, metrics) for item in section["items"]]
        sections.append({
            "id": section["id"],
            "name": section["name"],
            "max_score": section["declared_max_score"],
            "score": sum(float(item["score"]) for item in items),
            "items": items,
        })
    return {
        "total_score": round(sum(section["score"] for section in sections), 2),
        "max_score": system["declared_total_score"],
        "sections": sections,
    }


def score_menu(rules: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    return _score_sections(rules, metrics, "recipe_score")


def score_exercise(rules: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    return _score_sections(rules, metrics, "exercise_score")


def score_red_line(
    rules: dict[str, Any],
    metrics: dict[str, Any],
    *,
    user_conditions: list[str] | None,
    domain: str | None = None,
) -> dict[str, Any]:
    if domain not in {None, "diet", "exercise"}:
        raise ValueError("Red-line scoring domain must be diet or exercise.")
    system = scoring_system(rules, "red_line_score")
    domain_scores = {
        name: {"total_score": 0.0, "max_score": 0.0, "item_ids": []}
        for name in ("diet", "exercise")
    }
    items = []
    for item in system["items"]:
        if not red_line_item_applies(item, user_conditions):
            continue
        item_domain = item["domain"]
        if item_domain not in domain_scores:
            raise ValueError(f"Invalid safety domain for {item['id']}: {item_domain}")
        if domain is not None and item_domain != domain:
            continue
        result = score_item(item, metrics)
        result["domain"] = item_domain
        items.append(result)
        group = domain_scores[item_domain]
        group["total_score"] += float(result["score"])
        group["max_score"] += float(result["max_score"])
        group["item_ids"].append(result["id"])

    for group in domain_scores.values():
        group["total_score"] = round(group["total_score"], 2)
        group["max_score"] = round(group["max_score"], 2)
    total = sum((float(item["score"]) for item in items), 0.0)
    maximum = sum(float(item["max_score"]) for item in items)
    sections = []
    if items:
        sections.append({
            "id": "red_line", "name": system["name"], "max_score": maximum,
            "score": total, "items": items,
        })
    return {
        "total_score": round(total, 2),
        "max_score": maximum,
        "catalog_max_score": system["declared_total_score"],
        "sections": sections,
        "domain_scores": domain_scores,
    }
