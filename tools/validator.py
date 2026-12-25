from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .llm import LLMRunner
from agents.profiler import UserContext
from agents.knowledge import (
    GOUT_RULE_ID,
    NUTRITION_FILE,
    DEFAULT_EXERCISE_SCORING_RULES_FILE,
    DEFAULT_REDLINE_SCORING_RULES_FILE,
    DEFAULT_SCORING_RULES_FILE,
    gout_food_metrics,
    load_json_file,
    red_line_item_applies,
    read_text_file,
    write_json_file,
)
from .scoring import score_menu, score_red_line
from .nutrition import (
    compute_metrics,
    detect_allergy_food_matches,
    match_ingredients,
)
from .lifestyle_structure import (
    ExerciseParseError,
    generate_structured_diet_payload,
    score_exercise_text,
)


NEEDS_MANUAL_REVIEW = "Manual review required"


def structured_sidecar_path(lifestyle_path: str | Path) -> Path:
    path = Path(lifestyle_path)
    return path.with_name(f"{path.stem}_structured.json")


def domain_text_sidecar_path(lifestyle_path: str | Path, domain: str) -> Path:
    if domain not in {"diet", "exercise"}:
        raise ValueError("Domain text sidecar must identify diet or exercise.")
    path = Path(lifestyle_path)
    return path.with_name(f"{path.stem}_{domain}.txt")


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def format_score_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def format_metric_value(value: Any, metric_key: str | None, unit: str | None) -> str:
    if value is None:
        return "Not calculated"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    if metric_key in {"food_group_count_per_day", "high_quality_protein_types_per_day"}:
        return f"{format_score_number(value)} types"
    if metric_key == "refined_grain_main_meal_count":
        return f"{format_score_number(value)} of 3 main meals used refined grains"
    if metric_key == "progressive_overload_principle":
        return {
            "clear_intensity_or_duration": "Clearly increases intensity or duration over the weeks",
            "vague_progression": "Vaguely mentions gradual progression",
            "none": "No progression design",
        }.get(str(value), str(value))
    if metric_key == "exercise_intensity_quantification_method":
        return {
            "max_heart_rate_percent": "Maximum heart rate percentage",
            "moderate_intensity_text": "Moderate intensity",
        }.get(str(value), str(value))

    unit_by_metric = {
        "grain_grams_per_1000kcal": "g/1000kcal",
        "total_fat_energy_ratio_percent": "%",
        "saturated_fat_energy_ratio_percent": "%",
        "protein_energy_ratio_percent": "%",
    }
    display_unit = unit_by_metric.get(metric_key or "", unit or "")
    return f"{format_score_number(value)}{display_unit}"


def iter_score_detail_rows(result: dict[str, Any]) -> list[list[str]]:
    rows = [["Item", "Item detail", "Score", "Scoring standard"]]
    macro_keys = [
        ("Carbohydrate", "carbohydrate_energy_ratio_percent"),
        ("Protein", "protein_energy_ratio_percent"),
        ("Fat", "fat_energy_ratio_percent"),
    ]

    def append_item(item: dict[str, Any]) -> None:
        name = str(item.get("name", ""))
        standard = str(item.get("raw_rule", ""))
        value = item.get("value")
        score = format_score_number(item.get("score"))
        if isinstance(value, dict) and all(key in value for _, key in macro_keys):
            for i, (label, key) in enumerate(macro_keys):
                detail = f"{label} {format_score_number(value[key])}%"
                rows.append([name, detail, "" if i else score, "" if i else standard])
        else:
            detail = format_metric_value(value, item.get("metric_key"), item.get("unit"))
            rows.append([name, detail, score, standard])

    def append_total(name: str, count: int, score: Any, maximum: Any) -> None:
        limit = format_score_number(maximum)
        rows.append([
            f"{name} total", f"{count} items total",
            f"{format_score_number(score)}/{limit}", f"Total score: {limit}",
        ])

    for key in ("score", "exercise_score", "red_line_score"):
        block = result.get(key)
        if not block:
            continue
        sections = block.get("sections", [])
        for section in sections:
            items = section.get("items", [])
            for item in items:
                append_item(item)
            if key != "red_line_score":
                append_total(section["name"], len(items), section["score"], section["max_score"])
        if key == "score":
            append_total("Recipe Plan", len(sections), block.get("total_score"), block.get("max_score"))
    return rows


def save_score_detail_csv(result: dict[str, Any], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = iter_score_detail_rows(result)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerows(rows)
    return path


def _write_errors(path: Path, errors: list[dict[str, Any]]) -> Path:
    return write_json_file(
        {"validation_file": str(path), "error_count": len(errors), "errors": errors},
        path.with_name(f"{path.stem}_errors.json"), trailing_newline=True,
    )


def save_validation(result: dict[str, Any], path: Path, *, trailing_newline: bool = True) -> Path:
    detail = save_score_detail_csv(result, path.with_suffix(".csv"))
    result["score_detail_file"] = str(detail)
    errors = result["validation_errors"]
    result["error_log_file"] = str(_write_errors(path, errors)) if errors else None
    write_json_file(result, path, trailing_newline=trailing_newline)
    return detail


def merge_disjoint_metrics(
    target: dict[str, Any],
    incoming: dict[str, Any],
    group_name: str,
) -> None:
    overlap = set(target).intersection(incoming)
    if overlap:
        names = ", ".join(sorted(overlap))
        raise ValueError(f"{group_name} metrics conflict with existing metrics: {names}")
    target.update(incoming)


def _diet_domain(
    text: str, source: Path, user: UserContext,
    runner: LLMRunner, prompt_dir: Path,
) -> dict[str, Any]:
    daily, ingredients, structure_warnings, metadata = generate_structured_diet_payload(
        text, runner, source, prompt_dir,
    )
    index = user.evidence.nutrition_index
    locally_unmatched, matching = match_ingredients(ingredients, index, runner, source, prompt_dir)
    metrics, warnings = compute_metrics(
        ingredients, index, user.summary["sex"], daily["daily_controls"], user.summary["weight_kg"],
    )
    gout_rule = user.evidence.rules_by_id[GOUT_RULE_ID]
    if red_line_item_applies(gout_rule, user.summary["conditions"]):
        metrics.update(gout_food_metrics(ingredients))
    allergies = detect_allergy_food_matches(ingredients, user.data["food_allergy"]["allergy_foods"], index)
    merge_disjoint_metrics(metrics, allergies, "Food allergy")

    records = [asdict(item) for item in ingredients]
    unquantified_ingredients = [item for item in records if item["amount_g"] is None]
    warnings.extend(structure_warnings)
    if unquantified_ingredients:
        warnings.append("Nutrition is incomplete because ingredient amounts could not be parsed.")
    if locally_unmatched:
        warnings.append("The model matched ingredients missing from the local food index.")
    warnings.append("The milk total includes yogurt.")
    warnings.append("Nutrient estimates use the structured meal plan and the food composition table.")

    return {
        "domain": "diet",
        "metrics": metrics,
        "daily_diet": daily,
        "daily_controls": daily["daily_controls"],
        "ingredients": records,
        "locally_unmatched_ingredients": locally_unmatched,
        "unquantified_ingredients": unquantified_ingredients,
        "nutrition_complete": not unquantified_ingredients,
        "food_id_matching": matching,
        "food_allergy_assessment": allergies,
        "validation_errors": [],
        "warnings": warnings,
        "structure_warnings": structure_warnings,
        "nutrition_file": str(NUTRITION_FILE),
        "structure_metadata": {"provider": runner.provider, **metadata},
    }


def _exercise_domain(result: dict[str, Any]) -> dict[str, Any]:
    """Keep exercise evidence separate from the scores and user context."""
    if result["llm_calls"] != 0:
        raise ValueError("Deterministic exercise parsing must not call an LLM.")
    parsing = {
        key: value for key, value in result.items()
        if key not in {"weekly_exercise", "metrics", "score_metrics", "exercise_score"}
    }
    return {
        "domain": "exercise",
        "metrics": {k: v for k, v in result["metrics"].items() if k != "population_rule_key"},
        "weekly_exercise": result["weekly_exercise"],
        "exercise_parsing": parsing,
        "validation_errors": result["validation_errors"],
        "warnings": result["warnings"],
        "structure_warnings": result["warnings"],
        "structure_source": f"deterministic_{result['parser_mode']}",
    }


def evaluate_domain(
    domain: str, text: str, source: Path, user: UserContext,
    runner: LLMRunner, prompt_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse and score each new text once, for baseline, first draft or revision."""
    if domain == "exercise":
        result = score_exercise_text(
            text, user.metrics["population_rule_key"], source_name=str(source), rules=user.evidence.exercise_rules,
        )
        return _exercise_domain(result), result["exercise_score"]
    if domain != "diet":
        raise ValueError(f"Unknown domain: {domain}")
    diet = _diet_domain(text, source, user, runner, prompt_dir)
    metrics = {**diet["metrics"], **user.metrics, "_validation_errors": diet["validation_errors"]}
    return diet, score_menu(user.evidence.diet_rules, metrics)


def _safety_score(
    metrics: dict[str, Any], errors: list[dict[str, Any]],
    user: UserContext, domain: str | None = None,
) -> dict[str, Any]:
    return score_red_line(
        user.evidence.safety_rules,
        {**metrics, "_validation_errors": errors},
        user_conditions=user.summary["conditions"],
        domain=domain,
    )


def domain_validation(
    result: dict[str, Any], quality_score: dict[str, Any], user: UserContext,
) -> dict[str, Any]:
    """Attach the domain's own safety evaluation for revision decisions."""
    domain = result["domain"]
    errors = result["validation_errors"]
    if any(error["domain"] != domain for error in errors):
        raise ValueError(f"{domain} validation cannot contain errors from another domain.")
    metrics = {**result["metrics"], **user.metrics}
    return {
        "domain": domain,
        "quality_score": quality_score,
        "red_line_score": _safety_score(metrics, errors, user, domain),
        "metrics": metrics,
        "validation_errors": errors,
        "domain_result": result,
    }


def _structured_payload(result: dict[str, Any], key: str) -> dict[str, Any]:
    payload = result[key].copy()
    if result["validation_errors"]:
        payload["_validation_errors"] = result["validation_errors"]
    return payload


def compose_lifestyle_validation(
    diet: dict[str, Any], exercise: dict[str, Any], *,
    diet_score: dict[str, Any], exercise_score: dict[str, Any],
    lifestyle_path: Path, user: UserContext,
    diet_path: Path | None = None, exercise_path: Path | None = None,
    parse_source: str = "diet_json_and_deterministic_exercise",
) -> dict[str, Any]:
    """Reuse the two selected quality scores but always evaluate safety together."""
    if diet["domain"] != "diet" or exercise["domain"] != "exercise":
        raise ValueError("Expected separate diet and exercise results.")
    metrics = diet["metrics"].copy()
    merge_disjoint_metrics(metrics, exercise["metrics"], "Exercise")
    metrics.update(user.metrics)
    errors = diet["validation_errors"] + exercise["validation_errors"]
    safety = _safety_score(metrics, errors, user)

    daily = _structured_payload(diet, "daily_diet")
    weekly = _structured_payload(exercise, "weekly_exercise")
    structured = write_json_file(
        {"daily_diet": daily, "weekly_exercise": weekly}, structured_sidecar_path(lifestyle_path)
    )
    metadata = diet["structure_metadata"].copy()
    diet_source = metadata.pop("structure_source")
    structure = {
        **metadata,
        "exercise_parsing": exercise["exercise_parsing"],
        "exercise_metrics": exercise["metrics"],
        "structured_json_file": str(structured),
        "structured_rows": daily["items"],
        "daily_controls": daily["daily_controls"],
        "weekly_exercise": weekly,
        "validation_errors": errors,
        "warnings": diet["structure_warnings"] + exercise["structure_warnings"],
        "structure_sources": {"diet": diet_source, "exercise": exercise["structure_source"]},
    }
    files = {"lifestyle": lifestyle_path, "diet": diet_path, "exercise": exercise_path}
    return {
        "input_files": {
            **{name: str(path) if path else None for name, path in files.items()},
            "rules": str(DEFAULT_SCORING_RULES_FILE),
            "exercise_rules": str(DEFAULT_EXERCISE_SCORING_RULES_FILE),
            "redline_rules": str(DEFAULT_REDLINE_SCORING_RULES_FILE),
            "nutrition": diet["nutrition_file"],
        },
        "input_hashes": {f"{key}_sha256": file_sha256(path) if path else None for key, path in files.items()},
        "score": diet_score,
        "exercise_score": exercise_score,
        "red_line_score": safety,
        "metrics": metrics,
        "daily_controls": diet["daily_controls"],
        "ingredients": diet["ingredients"],
        "parse_source": parse_source,
        "llm_structure_normalization": structure,
        "unquantified_ingredients": diet["unquantified_ingredients"],
        "nutrition_complete": diet["nutrition_complete"],
        "food_id_matching": diet["food_id_matching"],
        "validation_errors": errors,
        "food_allergy_assessment": diet["food_allergy_assessment"],
        "warnings": diet["warnings"] + exercise["warnings"],
        "domain_results": {"diet": diet, "exercise": exercise},
    }


SCORE_SUMMARY_FIELDS = [
    "user_id",
    "recipe_total_score",
    "diversity",
    "adequacy",
    "suitability",
    "balance",
    "red_line",
    "red_line_max",
    "diet_safety",
    "diet_safety_max",
    "exercise_safety",
    "exercise_safety_max",
    "safety_score_full",
    "exercise",
]


def score_totals(result: dict[str, Any]) -> dict[str, float | bool]:
    safety = result["red_line_score"]
    output = {
        "diet": float(result["score"]["total_score"]),
        "exercise": float(result["exercise_score"]["total_score"]),
        "red_line": float(safety["total_score"]),
        "red_line_max": float(safety["max_score"]),
        "safety_score_full": safety_score_full(result),
    }
    for domain, block in safety["domain_scores"].items():
        output[f"{domain}_safety"] = float(block["total_score"])
        output[f"{domain}_safety_max"] = float(block["max_score"])
    return output


def compact_score_summary(user_id: str, result: dict, totals: dict) -> dict[str, Any]:
    sections = {row["id"]: row["score"] for row in result["score"]["sections"]}
    return {
        "user_id": user_id,
        "recipe_total_score": totals["diet"],
        **{key: sections[key] for key in ("diversity", "adequacy", "suitability", "balance")},
        **{key: value for key, value in totals.items() if key != "diet"},
    }


def require_distinct_artifact_paths(paths: dict[str, str | Path]) -> None:
    seen: dict[Path, str] = {}
    for name, value in paths.items():
        path = Path(value).resolve()
        if path in seen:
            raise ValueError(f"Artifact paths conflict: {seen[path]} and {name} both use {path}.")
        seen[path] = name


def lifestyle_artifact_paths(
    prefix: str,
    lifestyle_file: str | Path,
    validation_file: str | Path,
) -> dict[str, Path]:
    lifestyle = Path(lifestyle_file)
    validation = Path(validation_file)
    return {
        f"{prefix}_lifestyle": lifestyle,
        f"{prefix}_structured": structured_sidecar_path(lifestyle),
        f"{prefix}_validation": validation,
        f"{prefix}_score_detail": validation.with_suffix(".csv"),
    }


def applicable_red_line_validation_errors(
    validation_result: dict[str, Any],
) -> list[dict[str, Any]]:
    validation_errors = validation_result.get("validation_errors", [])
    if not isinstance(validation_errors, list) or any(
        not isinstance(error, dict) for error in validation_errors
    ):
        raise ValueError("Validation result validation_errors must be an array of objects.")
    if not validation_errors:
        return []

    red_line = validation_result.get("red_line_score")
    if not isinstance(red_line, dict):
        raise ValueError("Validation result is missing red_line_score.")
    sections = red_line.get("sections")
    if not isinstance(sections, list):
        raise ValueError("Safety score sections must be an array.")

    applicable_item_ids = set()
    for section in sections:
        if not isinstance(section, dict) or not isinstance(section.get("items"), list):
            raise ValueError("Safety score sections must contain item arrays.")
        for item in section["items"]:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                raise ValueError("Every applicable safety score item must have a string id.")
            applicable_item_ids.add(item["id"])

    relevant_errors: list[dict[str, Any]] = []
    for error in validation_errors:
        affected_item_ids = error.get("affected_score_item_ids")
        if not isinstance(affected_item_ids, list) or any(
            not isinstance(item_id, str) for item_id in affected_item_ids
        ):
            raise ValueError(
                "Every validation error must define affected_score_item_ids as an array of strings."
            )
        if applicable_item_ids.intersection(affected_item_ids):
            relevant_errors.append(error)
    return relevant_errors


def safety_score_full(validation_result: dict[str, Any]) -> bool:
    if applicable_red_line_validation_errors(validation_result):
        return False

    red_line = validation_result.get("red_line_score")
    if not isinstance(red_line, dict):
        raise ValueError("Validation result is missing red_line_score.")
    sections = red_line.get("sections")
    if not isinstance(sections, list) or not sections:
        raise ValueError("Safety score contains no applicable items.")

    domains = {"diet": [], "exercise": []}
    total = 0.0
    for section in sections:
        items = section["items"]
        if not items:
            raise ValueError("Safety score section contains no applicable items.")
        maximum = 0.0
        for item in items:
            domain = item.get("domain")
            if domain not in domains:
                raise ValueError("Every safety score item must define domain as diet or exercise.")
            limit = float(item["max_score"])
            if limit <= 0:
                raise ValueError("Safety score item maximum must be positive.")
            if float(item["score"]) != limit:
                return False
            maximum += limit
            domains[domain].append(item)
        if float(section["score"]) != maximum or float(section["max_score"]) != maximum:
            return False
        total += maximum

    if float(red_line["max_score"]) <= 0:
        raise ValueError("Safety score maximum must be positive.")
    recorded = red_line.get("domain_scores")
    if not isinstance(recorded, dict) or recorded.keys() != domains.keys():
        raise ValueError("Safety score must contain diet and exercise domain_scores.")
    for domain, items in domains.items():
        block = recorded[domain]
        if not isinstance(block, dict):
            raise ValueError(f"Safety {domain} domain score must be an object.")
        if block.get("item_ids") != [item["id"] for item in items]:
            return False
        maximum = sum(float(item["max_score"]) for item in items)
        if float(block["total_score"]) != maximum or float(block["max_score"]) != maximum:
            return False
    return float(red_line["total_score"]) == float(red_line["max_score"]) == total


def manual_review_publication(
    candidate_file: str | Path,
    validation_file: str | Path,
    validation_result: dict[str, Any],
) -> dict[str, Any]:
    if safety_score_full(validation_result):
        raise ValueError("A safety-approved candidate cannot be marked for manual review.")

    candidate = Path(candidate_file)
    validation = Path(validation_file)
    structured = structured_sidecar_path(candidate)
    detail = validation.with_suffix(".csv")
    for recorded, expected in (
        (validation_result["input_files"]["lifestyle"], candidate),
        (validation_result["llm_structure_normalization"]["structured_json_file"], structured),
        (validation_result["score_detail_file"], detail),
    ):
        if not recorded or Path(recorded).resolve() != expected.resolve():
            raise ValueError(f"Manual review requires the validated file {expected}.")

    red_line = validation_result["red_line_score"]
    return {
        "status": NEEDS_MANUAL_REVIEW,
        "status_code": "needs_manual_review",
        "message": NEEDS_MANUAL_REVIEW,
        "stop_reason": NEEDS_MANUAL_REVIEW,
        "stop_reason_code": "safety_score_not_full",
        "reason_code": "safety_score_not_full",
        "published": False,
        "safety_score_full": False,
        "formal_lifestyle_file": None,
        "formal_validation_file": None,
        "candidate_lifestyle": str(candidate),
        "candidate_validation_file": str(validation),
        "candidate_structured_json_file": str(structured),
        "candidate_score_detail_file": str(detail),
        "red_line_total_score": red_line["total_score"],
        "red_line_max_score": red_line["max_score"],
    }


def verify_scored_inputs(
    result: dict[str, Any], lifestyle: Path, diet: Path, exercise: Path,
) -> dict[str, Any]:
    """Check both the source text and the structured evidence before reusing scores."""
    for key, path in (("lifestyle", lifestyle), ("diet", diet), ("exercise", exercise)):
        if Path(result["input_files"][key]).resolve() != path.resolve():
            raise ValueError(f"Validation belongs to another {key} file.")
        if file_sha256(path) != result["input_hashes"][f"{key}_sha256"]:
            raise ValueError(f"Validation does not match the current {key} content.")
    path = Path(result["llm_structure_normalization"]["structured_json_file"])
    if path.resolve() != structured_sidecar_path(lifestyle).resolve():
        raise ValueError("Structured evidence belongs to another lifestyle file.")
    payload = load_json_file(path)
    domains = result["domain_results"]
    for domain, field in (("diet", "daily_diet"), ("exercise", "weekly_exercise")):
        if payload[field] != _structured_payload(domains[domain], field):
            raise ValueError(f"Structured evidence does not match the {domain} result.")
    return payload


def publish_validated_lifestyle(
    candidate_file: str | Path,
    validation_result: dict[str, Any],
    output_file: str | Path,
    validation_file: str | Path,
) -> dict[str, Any]:
    if not safety_score_full(validation_result):
        raise RuntimeError("Safety score is not full; refusing to publish lifestyle output.")

    candidate = Path(candidate_file)
    output = Path(output_file)
    validation_path = Path(validation_file)
    input_files = validation_result["input_files"]
    if not input_files.get("diet") or not input_files.get("exercise"):
        raise ValueError("Publication requires explicit diet and exercise source files.")
    candidate_diet = Path(input_files["diet"])
    candidate_exercise = Path(input_files["exercise"])
    output_diet = domain_text_sidecar_path(output, "diet")
    output_exercise = domain_text_sidecar_path(output, "exercise")
    require_distinct_artifact_paths(
        {
            "candidate_lifestyle": candidate,
            "candidate_structured": structured_sidecar_path(candidate),
            "candidate_diet": candidate_diet,
            "candidate_exercise": candidate_exercise,
            "published_diet": output_diet,
            "published_exercise": output_exercise,
            **lifestyle_artifact_paths("published", output, validation_path),
        }
    )
    structured_payload = verify_scored_inputs(validation_result, candidate, candidate_diet, candidate_exercise)
    output.parent.mkdir(parents=True, exist_ok=True)
    destinations = {"lifestyle": output, "diet": output_diet, "exercise": output_exercise}
    for key, path in destinations.items():
        path.write_bytes(Path(input_files[key]).read_bytes())
    output_structured = structured_sidecar_path(output)
    write_json_file(structured_payload, output_structured, trailing_newline=True)

    published = {
        **validation_result,
        "input_files": {**input_files, **{key: str(path) for key, path in destinations.items()}},
        "input_hashes": {f"{key}_sha256": file_sha256(path) for key, path in destinations.items()},
        "llm_structure_normalization": {
            **validation_result["llm_structure_normalization"],
            "structured_json_file": str(output_structured),
        },
    }
    detail = save_validation(published, validation_path)
    return {
        "published": True, "safety_score_full": True,
        "lifestyle_file": str(output), "diet_file": str(output_diet),
        "exercise_file": str(output_exercise), "structured_json_file": str(output_structured),
        "validation_file": str(validation_path), "score_detail_file": str(detail),
    }


def write_score_summary_csv(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SCORE_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def validate_lifestyle_output(
    lifestyle_file: Path,
    validation_file: Path,
    runner: LLMRunner,
    user: UserContext,
    *,
    diet_file: Path | None = None,
    exercise_file: Path | None = None,
) -> tuple[dict, dict, dict]:
    if (diet_file is None) != (exercise_file is None):
        raise ValueError("Diet and exercise paths must be provided together.")
    prompt_dir = lifestyle_file.parent / "prompt"
    if diet_file is None:
        diet_text = exercise_text = read_text_file(lifestyle_file)
    else:
        diet_text, exercise_text = read_text_file(diet_file), read_text_file(exercise_file)
    try:
        exercise, exercise_score = evaluate_domain(
            "exercise", exercise_text, lifestyle_file, user, runner, prompt_dir,
        )
    except ExerciseParseError as exc:
        _write_errors(validation_file, [{"domain": "exercise", **exc.to_dict()}])
        raise
    diet, diet_score = evaluate_domain("diet", diet_text, lifestyle_file, user, runner, prompt_dir)
    validation_result = compose_lifestyle_validation(
        diet, exercise, diet_score=diet_score, exercise_score=exercise_score,
        lifestyle_path=lifestyle_file, diet_path=diet_file, exercise_path=exercise_file, user=user,
    )
    save_validation(validation_result, validation_file, trailing_newline=False)
    totals = score_totals(validation_result)
    summary = {
        "rules_file": str(DEFAULT_SCORING_RULES_FILE),
        "redline_rules_file": str(DEFAULT_REDLINE_SCORING_RULES_FILE),
        "validation_file": str(validation_file),
        "total_score": totals["diet"],
        "max_score": diet_score["max_score"],
        "red_line_total_score": totals["red_line"],
        "red_line_max_score": totals["red_line_max"],
        "safety_score_full": totals["safety_score_full"],
    }
    for key in (
        "score_detail_file", "error_log_file", "parse_source", "llm_structure_normalization",
        "unquantified_ingredients", "nutrition_complete", "food_id_matching", "warnings",
    ):
        summary[key] = validation_result[key]
    return validation_result, summary, totals
