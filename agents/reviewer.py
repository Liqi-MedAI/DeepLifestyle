"""Reviewer Agent. Score and revise each domain, then apply the publication gate."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from tools.llm import LLMRunner
from . import advisor
from .profiler import METRIC_DISPLAY_NAMES, UserContext
from .knowledge import (
    GOUT_RULE_ID,
    RULE_FILES,
    gout_guideline_text,
    read_text_file,
    write_json_file,
    write_text_file,
)
from tools.validator import (
    applicable_red_line_validation_errors,
    compact_score_summary,
    compose_lifestyle_validation,
    domain_text_sidecar_path,
    domain_validation,
    evaluate_domain,
    file_sha256,
    lifestyle_artifact_paths,
    manual_review_publication,
    publish_validated_lifestyle,
    save_validation,
    score_totals,
    structured_sidecar_path,
    validate_lifestyle_output,
    verify_scored_inputs,
)


TARGET_SCORE = 98.0
DOMAINS = ("diet", "exercise")
CONTEXT_KEYS = {"population_rule_key", "sex", "labor_intensity"}
DIRECT_KEYS = {"gte", "gt", "lte", "lt", "eq", "value"}
DISPLAY_NAMES = {
    "exercise.aerobic_minutes_per_week": "Weekly moderate-intensity aerobic duration",
    "adequacy.grain_grams_per_1000kcal": "Total grain weight per energy intake",
    "adequacy.fiber_grams": "Dietary fiber",
    "adequacy.calcium_mg": "Calcium",
    "adequacy.iron_mg": "Iron",
    "suitability.saturated_fat_energy_ratio": "Saturated-fat energy ratio",
    "suitability.cholesterol_mg": "Cholesterol",
    "suitability.protein_energy_ratio": "Protein energy ratio",
    "balance.macronutrient_ratio": "Macronutrient ratio",
}
SPECIAL_REQUIREMENTS = {
    "exercise.daily_step_plan": (
        "include baseline daily-step recording and a clear week-by-week step-increase plan. "
        "Schedule baseline recording instead of inventing a completed baseline value"
    ),
    "exercise.structure_complete": (
        "include both warm-up and stretching in the scheduled training structure"
    ),
    "exercise.progressive_overload_principle": (
        "clearly state that exercise intensity or duration increases over the weeks"
    ),
    "exercise.intensity_quantification_method": (
        "use HRR, percentage of maximum heart rate, or RPE"
    ),
    "exercise.sedentary_behavior_reduction": (
        "include advice to reduce sedentary time; a fixed activity interval is not required"
    ),
}
MAX_QUALITY_REVISION_ROUNDS = 3
MAX_SAFETY_REVISION_ROUNDS = 3


@dataclass(frozen=True)
class DomainState:
    domain: str
    text_path: Path
    structured_path: Path
    validation_path: Path
    validation: dict[str, Any]

    @cached_property
    def failed_items(self) -> list[dict]:
        return [
            item for section in self.validation["red_line_score"]["sections"]
            for item in section["items"] if float(item["score"]) < float(item["max_score"])
        ]

    @cached_property
    def failed_ids(self) -> list[str]:
        return [item["id"] for item in self.failed_items]

    @cached_property
    def safety_errors(self) -> list[dict]:
        return applicable_red_line_validation_errors(self.validation)

    @property
    def safety_full(self) -> bool:
        score = self.validation["red_line_score"]["domain_scores"][self.domain]
        return not self.safety_errors and (score["max_score"] == 0 or score["total_score"] == score["max_score"])


def score_base(
    paths: dict[str, Path], user: UserContext, diet_runner: LLMRunner,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score the baseline once, without applying revision."""
    validation, summary, totals = validate_lifestyle_output(
        paths["base_lifestyle_file"], paths["base_lifestyle_validation_file"],
        diet_runner, user,
    )
    return summary, compact_score_summary(user.summary["user_id"], validation, totals)


def review_plan(
    paths: dict[str, Path],
    user: UserContext,
    runner: LLMRunner,
    diet_runner: LLMRunner,
    *,
    print_prompt: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    source = paths["lifestyle_candidate_file"]
    diet_source = paths["lifestyle_candidate_diet_file"]
    exercise_source = paths["lifestyle_candidate_exercise_file"]
    initial_path = paths["lifestyle_candidate_validation_file"]
    output = paths["lifestyle_revision_file"]
    validation_output = paths["lifestyle_revision_validation_file"]
    plan_output = paths["lifestyle_revision_plan_file"]
    work_dir = paths["user_results_dir"] / "lifestyle_revision"
    user_path = work_dir / "00_user_data.json"
    public = {
        "source_lifestyle": source, "source_diet": diet_source, "source_exercise": exercise_source,
        "initial_validation": initial_path, "plan_output": plan_output,
        "output_diet": domain_text_sidecar_path(output, "diet"),
        "output_exercise": domain_text_sidecar_path(output, "exercise"),
        **lifestyle_artifact_paths("output", output, validation_output),
    }
    work_root = work_dir.resolve()
    for name, path in public.items():
        if path.resolve().is_relative_to(work_root):
            raise ValueError(f"Revision path {name} must be outside work_dir.")
    initial, summary, initial_scores = validate_lifestyle_output(
        source, initial_path, diet_runner, user, diet_file=diet_source, exercise_file=exercise_source,
    )
    summary.update(
        artifact_role="revision_candidate", published=False,
        candidate_validation_file=summary.pop("validation_file"),
        candidate_score_detail_file=summary.pop("score_detail_file"),
    )
    write_json_file(user.data, user_path, trailing_newline=True)
    verify_scored_inputs(initial, source, diet_source, exercise_source)
    states, quality_plans, safety_plans = _revise_domains(
        initial, user, work_dir, runner, diet_runner, print_prompt,
    )
    final_diet = write_text_file(_read_state_text(states["diet"]), work_dir / "final_candidate_diet.txt")
    final_exercise = write_text_file(_read_state_text(states["exercise"]), work_dir / "final_candidate_exercise.txt")
    diet, exercise = read_text_file(final_diet), read_text_file(final_exercise)
    candidate_protocol = write_text_file(
        advisor.build_sectioned_lifestyle_text(diet, exercise), work_dir / "final_candidate_protocol.txt"
    )
    candidate = write_text_file(
        advisor.merge_lifestyle_for_publication(diet, exercise), work_dir / "final_candidate.txt"
    )
    candidate_validation = work_dir / "final_candidate_score.json"
    final_result = compose_lifestyle_validation(
        states["diet"].validation["domain_result"],
        states["exercise"].validation["domain_result"],
        lifestyle_path=candidate,
        diet_path=final_diet,
        exercise_path=final_exercise,
        diet_score=states["diet"].validation["quality_score"],
        exercise_score=states["exercise"].validation["quality_score"],
        user=user,
        parse_source="independent_quality_then_safety_revision",
    )
    candidate_detail = save_validation(final_result, candidate_validation)
    final_scores = score_totals(final_result)
    safety_summary = _safety_summary(final_scores, safety_plans)
    all_rounds = [
        record for phase in (quality_plans, safety_plans)
        for domain in DOMAINS for record in phase[domain]["rounds"]
    ]
    plan: dict[str, Any] = {
        "workflow_engine": "quality_then_domain_safety_revision",
        "source_template": str(source),
        "source_diet": str(diet_source),
        "source_exercise": str(exercise_source),
        "user_data_file": str(user_path),
        "initial_validation_file": str(initial_path),
        "initial_scores": initial_scores,
        "scoring_rule_files": [str(path) for path in RULE_FILES],
        "quality_target_score": TARGET_SCORE,
        "max_quality_rounds_per_domain": MAX_QUALITY_REVISION_ROUNDS,
        "max_safety_rounds_per_domain": MAX_SAFETY_REVISION_ROUNDS,
        "quality_revision": quality_plans,
        "safety_revision": safety_plans,
        "rounds": all_rounds,
        "completed_rounds": len(all_rounds),
        "candidate_lifestyle": str(candidate),
        "candidate_protocol_file": str(candidate_protocol),
        "candidate_diet_file": str(final_diet),
        "candidate_exercise_file": str(final_exercise),
        "candidate_structured_json_file": str(structured_sidecar_path(candidate)),
        "candidate_validation_file": str(candidate_validation),
        "candidate_score_detail_file": str(candidate_detail),
        "final_scores": final_scores,
        "safety_summary": safety_summary,
        "safety_score_full": safety_summary["safety_score_full"],
        "red_line_total_score": final_result["red_line_score"]["total_score"],
        "red_line_max_score": final_result["red_line_score"]["max_score"],
        "published": False,
        "plan_file": str(plan_output),
    }
    if safety_summary["safety_score_full"]:
        publication = publish_validated_lifestyle(candidate, final_result, output, validation_output)
        plan.update(
            status="completed", status_code="completed", stop_reason="safety_full", published=True,
            revised_lifestyle=publication["lifestyle_file"],
            revised_diet_file=publication["diet_file"],
            revised_exercise_file=publication["exercise_file"],
            structured_json_file=publication["structured_json_file"],
            validation_file=publication["validation_file"],
            score_detail_file=publication["score_detail_file"],
        )
        scores = compact_score_summary(user.summary["user_id"], final_result, final_scores)
    else:
        publication = manual_review_publication(candidate, candidate_validation, final_result)
        plan.update(publication)
        scores = None

    write_json_file(plan, plan_output, trailing_newline=True)
    return {
        "lifestyle_validation": summary,
        "lifestyle_revision": plan,
        "lifestyle_publication": publication,
    }, scores


def _revise_domains(
    initial: dict, user: UserContext, work_dir: Path,
    runner: LLMRunner, diet_runner: LLMRunner, print_prompt: bool,
) -> tuple[dict[str, DomainState], dict, dict]:
    states = {}
    for domain in DOMAINS:
        result = initial["domain_results"][domain]
        quality = initial["score" if domain == "diet" else "exercise_score"]
        states[domain] = _save_domain_state(
            domain=domain, text_path=Path(initial["input_files"][domain]),
            validation_path=work_dir / f"00_{domain}_score.json",
            structured_path=work_dir / f"00_{domain}_structured.json",
            validation=domain_validation(result, quality, user),
        )
    quality_plans, safety_plans = {}, {}
    for phase, plans in (("quality", quality_plans), ("safety", safety_plans)):
        for domain in DOMAINS:
            other = "exercise" if domain == "diet" else "diet"
            states[domain], plans[domain] = _revise_domain(
                states[domain], phase=phase, user=user,
                runner=runner, work_dir=work_dir / phase / domain,
                diet_runner=diet_runner,
                other_domain_text=_read_state_text(states[other]), print_prompt=print_prompt,
            )
    return states, quality_plans, safety_plans


def _revise_domain(
    current: DomainState,
    *,
    phase: str,
    user: UserContext,
    runner: LLMRunner,
    work_dir: Path,
    diet_runner: LLMRunner,
    other_domain_text: str,
    print_prompt: bool,
) -> tuple[DomainState, dict[str, Any]]:
    domain = current.domain
    work_dir.mkdir(parents=True, exist_ok=True)
    quality = phase == "quality"
    limit = MAX_QUALITY_REVISION_ROUNDS if quality else MAX_SAFETY_REVISION_ROUNDS
    rounds: list[dict[str, Any]] = []
    rejected_foods = []

    reached = (
        _quality_total(current.validation) >= TARGET_SCORE if quality
        else current.safety_full
    )
    for domain_round in range(1, limit + 1):
        if reached:
            break
        text = _read_state_text(current)
        if quality:
            prompt = build_quality_revision_prompt(
                domain=domain, user=user,
                section_text=text, validation=current.validation,
                additional_unmatched=rejected_foods if domain == "diet" else None,
            )
        else:
            prompt = _safety_revision_prompt(current, text, user)
        stem = f"{phase}_{domain}_round{domain_round}"
        response = advisor.request_revision(runner, prompt, phase, domain, stem, work_dir, print_prompt)
        record = _response_record(
            phase=phase, domain=domain, domain_round=domain_round,
            prompt_path=work_dir / f"{stem}_prompt.txt",
            response_path=work_dir / f"{stem}_response.txt",
            source=current,
        )
        rounds.append(record)
        try:
            candidate_text = _validated_response_text(response, domain, other_domain_text)
            candidate_path = write_text_file(candidate_text, work_dir / f"{stem}_candidate.txt")
            candidate = validate_domain_file(
                domain, candidate_path, work_dir / f"{stem}_score.json",
                user=user, work_dir=work_dir, diet_runner=diet_runner,
            )
        except ValueError as exc:
            record.update(
                rejection_reason="candidate_validation_error",
                rejection_detail=f"{type(exc).__name__}: {exc}",
            )
            continue

        if quality:
            reason = _quality_candidate_rejection_reason(current.validation, candidate.validation)
            record["candidate_quality_score"] = _quality_total(candidate.validation)
            if reason is not None and domain == "diet":
                rejected_foods.extend(candidate.validation["domain_result"].get("locally_unmatched_ingredients", []))
        else:
            reason = _safety_candidate_rejection_reason(current, candidate)
            record["candidate_failed_red_line_ids"] = candidate.failed_ids
            record["candidate_safety_score_full"] = candidate.safety_full
        record.update(
            candidate_text_file=str(candidate.text_path),
            candidate_structured_json_file=str(candidate.structured_path),
            candidate_validation_file=str(candidate.validation_path),
            rejection_reason=reason,
        )
        if reason is None:
            record.update(accepted=True, status="accepted")
            current = candidate
            reached = (
                record["candidate_quality_score"] >= TARGET_SCORE if quality
                else record["candidate_safety_score_full"]
            )

    plan = {
        "domain": domain,
        "max_rounds": limit,
        "rounds": rounds,
        "final_text_file": str(current.text_path),
        "final_validation_file": str(current.validation_path),
    }
    if quality:
        plan.update(
            target_score=TARGET_SCORE,
            target_reached=reached,
            final_score=_quality_total(current.validation),
            stop_reason="quality_target_reached" if reached else "quality_round_limit_reached",
        )
        if not rounds:
            plan["stop_reason"] = "quality_target_already_reached"
    else:
        plan["safety_score_full"] = reached
        if rounds:
            plan.update(
                stop_reason="safety_repaired" if reached else "safety_round_limit_reached",
                failed_red_line_ids=current.failed_ids,
                validation_errors=current.safety_errors,
            )
        else:
            plan["stop_reason"] = "safety_already_full"
    return current, plan


def _quality_total(validation: dict[str, Any]) -> float:
    return float(validation["quality_score"]["total_score"])


def _quality_issue_count(validation: dict[str, Any]) -> int:
    partial = sum(
        float(item["score"]) < float(item["max_score"])
        for section in validation["quality_score"]["sections"]
        for item in section["items"]
    )
    result = validation["domain_result"]
    if result["domain"] == "exercise":
        evidence = result["exercise_parsing"]["item_evidence"]
        return partial + sum(item["status"] == "unclear" for item in evidence.values())
    return partial + len(result["unquantified_ingredients"])


def _quality_candidate_rejection_reason(
    source: dict[str, Any], candidate: dict[str, Any]
) -> str | None:
    if source.get("domain") != candidate.get("domain"):
        return "candidate_domain_changed"
    if source["quality_score"]["max_score"] != candidate["quality_score"]["max_score"]:
        return "quality_maximum_changed"
    before, after = _quality_total(source), _quality_total(candidate)
    if after < before:
        return "quality_score_decreased"
    if after == before and _quality_issue_count(candidate) >= _quality_issue_count(source):
        return "quality_not_improved"
    return None


def _safety_candidate_rejection_reason(source: DomainState, candidate: DomainState) -> str | None:
    if source.domain != candidate.domain:
        return "candidate_domain_changed"
    before = source.validation["red_line_score"]
    after = candidate.validation["red_line_score"]
    if float(before["max_score"]) != float(after["max_score"]):
        return "red_line_maximum_changed"
    source_failed = set(source.failed_ids)
    candidate_failed = set(candidate.failed_ids)
    new_failed = candidate_failed - source_failed
    if new_failed:
        return "new_failed_red_line_items:" + ",".join(sorted(new_failed))
    before_errors = len(source.safety_errors)
    after_errors = len(candidate.safety_errors)
    if after_errors > before_errors:
        return "validation_errors_increased"
    score_improved = after["total_score"] > before["total_score"]
    issues_reduced = len(candidate_failed) + after_errors < len(source_failed) + before_errors
    if not score_improved and not issues_reduced:
        return "target_safety_issues_not_reduced"
    return None


def _safety_issues(
    items: list[dict], result: dict, rules: dict[str, dict], errors: Sequence[dict] = (),
) -> str:
    issue_template = advisor.prompt_template("lifestyle")["issue"]
    blocks: list[str] = []
    for item in items:
        rule = rules[item["id"]]
        if item["id"] == GOUT_RULE_ID:
            correction = gout_guideline_text()
        elif rule["scoring"]["type"] == "boolean_lookup":
            correction = re.sub(
                r"\s*=\s*(\d+(?:\.\d+)?)(?=[;.]|$)",
                lambda match: " (required)" if float(match[1]) == float(rule["max_score"])
                else " (not compliant)",
                rule["raw_rule"],
            ).replace("this score", "this requirement")
        else:
            correction = requirement(rule, {})
        details = list(dict.fromkeys(
            issue["message"] + (f" Source: {issue['source_text']}" if issue.get("source_text") else "")
            for issue in errors
            if item["id"] in issue["affected_score_item_ids"]
        ))
        if details:
            problem = "Cannot determine compliance: " + " ".join(details)
        elif item.get("invalid_source_fields"):
            problem = "Cannot determine compliance; invalid source: " + ", ".join(item["invalid_source_fields"])
        elif item.get("value") is None:
            problem = "Cannot determine the current value from the plan."
        else:
            problem = current_value(item)
            if item["id"] == GOUT_RULE_ID:
                metrics = result["domain_result"]["metrics"]
                matches = metrics["gout_avoided_food_matches"] + metrics["gout_limited_food_matches"]
                problem = "Food list matches: " + ", ".join(
                    f"{row['raw_name']} ({row['meal']})" for row in matches
                )
        blocks.append(issue_template.format(name=rule["name"], current=problem, requirement=correction))
    return "\n\n".join(blocks)


def _safety_revision_prompt(state: DomainState, section_text: str, user: UserContext) -> str:
    domain, result = state.domain, state.validation
    failed_items = state.failed_items
    if not failed_items:
        raise ValueError(f"Unsafe {domain} validation has no repairable safety evidence.")
    template = advisor.prompt_template("safety")
    return template["body"].format(
        plan_label="meal plan" if domain == "diet" else "exercise plan",
        user_fields=user.fields,
        safety_issues=_safety_issues(failed_items, result, user.evidence.rules_by_id, state.safety_errors),
        exercise_clarification=_exercise_clarification(template, result, failed_items) if domain == "exercise" else "",
        source_marker=f"SOURCE_{domain.upper()}",
        current_plan=section_text,
        output_requirements=advisor.prompt_template("lifestyle")[f"{domain}_output_requirements"],
    )


def _validated_response_text(
    response: Any,
    domain: str,
    other_domain_text: str | None = None,
) -> str:
    if not isinstance(response, dict) or not isinstance(response.get("response_text"), str):
        raise ValueError(f"{domain} revision response_text must be a string.")
    text = response["response_text"]
    advisor.validate_response_text(text, f"{domain} revision")
    if advisor.DIET_MARKER in text or advisor.EXERCISE_MARKER in text:
        raise ValueError("A single-domain revision must not contain machine DOMAIN markers.")
    if other_domain_text:
        normalized_response = text.replace("\r\n", "\n")
        normalized_other = other_domain_text.replace("\r\n", "\n").strip()
        if normalized_other and normalized_other in normalized_response:
            raise ValueError(
                f"{domain} revision response contains the unchanged other domain."
            )
    return text


def _save_domain_state(
    *,
    domain: str,
    text_path: Path,
    validation_path: Path,
    validation: dict[str, Any],
    structured_path: Path | None = None,
) -> DomainState:
    if domain not in DOMAINS or validation["domain"] != domain:
        raise ValueError(f"Expected a {domain} single-domain validation.")
    structured_path = structured_path or structured_sidecar_path(text_path)
    field = "daily_diet" if domain == "diet" else "weekly_exercise"
    write_json_file({field: validation["domain_result"][field]}, structured_path, trailing_newline=True)
    validation["input_file"] = str(text_path)
    validation["input_sha256"] = file_sha256(text_path)
    validation["structured_json_file"] = str(structured_path)
    write_json_file(validation, validation_path, trailing_newline=True)
    return DomainState(domain, text_path, structured_path, validation_path, validation)


def _read_state_text(state: DomainState) -> str:
    recorded_path = state.validation.get("input_file")
    recorded_hash = state.validation.get("input_sha256")
    if not isinstance(recorded_path, str) or Path(recorded_path).resolve() != state.text_path.resolve():
        raise ValueError(f"{state.domain} state validation belongs to another text file.")
    if not isinstance(recorded_hash, str) or file_sha256(state.text_path) != recorded_hash:
        raise ValueError(f"{state.domain} state text changed after validation.")
    return read_text_file(state.text_path)


def validate_domain_file(
    domain: str, text_path: Path, validation_path: Path, *,
    user: UserContext, work_dir: Path, diet_runner: LLMRunner,
) -> DomainState:
    result, quality = evaluate_domain(
        domain, read_text_file(text_path), text_path, user, diet_runner, work_dir / "scoring",
    )
    return _save_domain_state(
        domain=domain, text_path=text_path, validation_path=validation_path,
        validation=domain_validation(result, quality, user),
    )


def _response_record(
    *,
    phase: str,
    domain: str,
    domain_round: int,
    prompt_path: Path,
    response_path: Path,
    source: DomainState,
) -> dict[str, Any]:
    return {
        "phase": phase,
        "domain": domain,
        "domain_round": domain_round,
        "accepted": False,
        "status": "rejected",
        "prompt_file": str(prompt_path),
        "response_file": str(response_path),
        "source_text_file": str(source.text_path),
        "source_validation_file": str(source.validation_path),
        "source_quality_score": _quality_total(source.validation),
        "source_failed_red_line_ids": source.failed_ids,
    }


def _safety_summary(totals: dict, plans: dict) -> dict[str, Any]:
    summary = {
        "total_score": totals["red_line"],
        "max_score": totals["red_line_max"],
        "safety_score_full": totals["safety_score_full"],
    }
    for domain in DOMAINS:
        summary[domain] = {
            "total_score": totals[f"{domain}_safety"],
            "max_score": totals[f"{domain}_safety_max"],
            "pass": plans[domain]["safety_score_full"],
        }
    if summary["safety_score_full"] != all(summary[domain]["pass"] for domain in DOMAINS):
        raise RuntimeError("Domain safety results disagree with the unified safety gate.")
    return summary


def full_score_clauses(
    rule: dict[str, Any], context: dict[str, str]
) -> list[dict[str, Any]]:
    scoring, metric = rule["scoring"], rule.get("metric_key")
    kind, maximum = scoring.get("type"), float(rule["max_score"])
    clauses: list[dict[str, Any]] = []

    if kind in {"range_with_relative_tolerance", "range_with_absolute_tolerance_pp"}:
        target = scoring.get("target_range")
        if not isinstance(metric, str) or not isinstance(target, dict):
            raise ValueError(f"Rule {rule['id']} has no target range.")
        clauses = [{metric: target}]
    elif kind == "sex_specific_ordered_bands":
        bands = (scoring.get("rules") or {}).get(context["sex"])
        if not isinstance(bands, list):
            raise ValueError(f"Rule {rule['id']} has no rule for sex={context['sex']}.")
        clauses = [
            band["condition"]
            for band in bands
            if float(band.get("score", -1)) == maximum
            and isinstance(band.get("condition"), dict)
        ]
    elif kind == "boolean_lookup":
        lookup = scoring.get("scores")
        if not isinstance(lookup, dict) or not isinstance(metric, str):
            raise ValueError(f"Rule {rule['id']} has an invalid boolean lookup.")
        clauses = [
            {metric: value == "true"}
            for value, score in lookup.items()
            if float(score) == maximum and value in {"true", "false"}
        ]
    elif kind == "ordered_bands":
        for band in scoring.get("bands", []):
            if float(band.get("score", -1)) != maximum:
                continue
            candidates = (
                [band["condition"]]
                if isinstance(band.get("condition"), dict)
                else band.get("condition_any", [])
            )
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                if any(
                    key in candidate and str(candidate[key]) != context[key]
                    for key in CONTEXT_KEYS
                ):
                    continue
                clause = {
                    key: value
                    for key, value in candidate.items()
                    if key not in CONTEXT_KEYS and key != "else"
                }
                if clause:
                    clauses.append(clause)
    else:
        raise ValueError(f"Unsupported scoring type in {rule['id']}: {kind}")

    clauses = [
        {metric: item} if metric and item and set(item) <= DIRECT_KEYS else item
        for item in clauses
    ]
    if metric and any(metric in item for item in clauses):
        clauses = [item for item in clauses if metric in item]
    unique = {
        json.dumps(item, ensure_ascii=False, sort_keys=True): item for item in clauses
    }
    if not unique:
        raise ValueError(f"Cannot derive a full-score requirement for {rule['id']}.")
    return list(unique.values())


def number_text(value: Any) -> str:
    number = float(value)
    return (
        str(int(number))
        if number.is_integer()
        else f"{number:.4f}".rstrip("0").rstrip(".")
    )


def range_text(bounds: dict[str, Any], unit: str = "") -> str:
    suffix = "% of total energy" if unit == "% energy" else f" {unit}".rstrip()

    def amount(value: Any) -> str:
        return f"{number_text(value)}{suffix}"

    if "eq" in bounds:
        return amount(bounds["eq"])
    if "gte" in bounds and "lte" in bounds:
        return f"{number_text(bounds['gte'])}-{number_text(bounds['lte'])}{suffix}"
    if "gte" in bounds:
        return f"at least {amount(bounds['gte'])}"
    if "gt" in bounds:
        return f"more than {amount(bounds['gt'])}"
    if "lte" in bounds:
        return f"no more than {amount(bounds['lte'])}"
    if "lt" in bounds:
        return f"less than {amount(bounds['lt'])}"
    if "value" in bounds:
        return str(bounds["value"])
    raise ValueError(f"Cannot format scoring bounds: {bounds}")


def requirement(rule: dict[str, Any], context: dict[str, str]) -> str:
    clauses = full_score_clauses(rule, context)
    rule_id = str(rule["id"])
    metric = rule.get("metric_key")
    unit = str(rule.get("unit") or "")
    if rule_id == "exercise.daily_step_plan" and any("baseline_steps_recorded" in clause for clause in clauses):
        return SPECIAL_REQUIREMENTS[rule_id]
    if rule_id in SPECIAL_REQUIREMENTS and rule_id != "exercise.daily_step_plan":
        return SPECIAL_REQUIREMENTS[rule_id]
    if rule_id == "balance.macronutrient_ratio":
        parts = [
            f"{METRIC_DISPLAY_NAMES.get(key, key)} {range_text(bounds)}%"
            for key, bounds in clauses[0].items()
        ]
        return f"{', '.join(parts[:-1])}, and {parts[-1]} of total energy"

    rendered: list[str] = []
    for clause in clauses:
        parts = []
        for key, value in clause.items():
            if isinstance(value, dict):
                text = range_text(value, unit)
                if key in METRIC_DISPLAY_NAMES and key != metric:
                    text = f"{METRIC_DISPLAY_NAMES[key]} {text}"
                parts.append(text)
            elif isinstance(value, bool):
                label = key.replace("_", " ")
                parts.append(label if value else f"no {label}")
            else:
                parts.append(str(value))
        rendered.append(" and ".join(parts))
    text = " or ".join(rendered)
    if rule_id == "exercise.aerobic_minutes_per_week":
        return f"durations in the Monday-Sunday schedule must total {text}"
    return text


def current_value(item: dict[str, Any]) -> str:
    value, unit = item.get("value"), str(item.get("unit") or "")
    if value is None:
        return "not stated"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, dict):
        return ", ".join(
            f"{METRIC_DISPLAY_NAMES.get(key, key)} {number_text(number)}"
            f"{'%' if key.endswith('_percent') else ''}"
            for key, number in value.items()
        )
    if isinstance(value, (int, float)):
        suffix = "% of energy" if unit == "% energy" else f" {unit}".rstrip()
        return f"{number_text(value)}{suffix}"
    return str(value)


def unmet_items(
    validation: dict[str, Any],
    domain: str,
    rules: dict[str, dict[str, Any]],
    context: dict[str, str],
    additional_unmatched: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    result = validation["domain_result"]
    exercise_evidence = result["exercise_parsing"]["item_evidence"] if domain == "exercise" else {}
    rows: list[dict[str, str]] = []
    for section in validation["quality_score"]["sections"]:
        for item in section["items"]:
            item_id = item["id"]
            evidence = exercise_evidence.get(item_id, {})
            if float(item.get("score", 0)) >= float(item.get("max_score", 0)) and evidence.get("status") != "unclear":
                continue
            rule = rules.get(item_id)
            if rule is None or float(rule["max_score"]) != float(
                item.get("max_score", 0)
            ):
                raise ValueError(f"Formal scoring rule mismatch for {item_id!r}.")
            name = DISPLAY_NAMES.get(item_id, str(rule.get("name") or item_id))
            rows.append(
                {
                    "id": item_id,
                    "name": name,
                    "current": current_value(item),
                    "requirement": requirement(rule, context),
                }
            )
            if domain == "exercise":
                unclear = evidence.get("status") == "unclear"
                if unclear and item.get("value") is None:
                    rows[-1]["current"] = "undetermined"
                elif unclear:
                    rows[-1]["current"] += " (confirmed portion only)"

    if domain == "diet":
        seen_unmatched: set[str] = set()
        for item in additional_unmatched or ():
            raw_name = str(item.get("raw_name", "")).strip()
            if not raw_name:
                raise ValueError("An unmatched ingredient has no raw_name.")
            identity = raw_name.casefold()
            if identity in seen_unmatched:
                continue
            seen_unmatched.add(identity)
            amount = item.get("amount_g")
            amount_text = (
                f"{number_text(amount)} g"
                if isinstance(amount, (int, float)) and not isinstance(amount, bool)
                else "amount shown in the source plan"
            )
            normalized = str(item.get("normalized_name", "")).strip() or raw_name
            rows.append({
                "id": f"nutrition.unmatched_ingredient:{normalized}",
                "name": f"Previously rejected unmatched ingredient: {raw_name}",
                "current": f"{raw_name}, {amount_text}",
                "requirement": (
                    "do not use this name again; use a nutritionally suitable ingredient "
                    "name that can be matched by the local nutrition table"
                ),
            })
        for item in result["unquantified_ingredients"]:
            raw_name = str(item.get("raw_name", "")).strip()
            if not raw_name:
                raise ValueError("An unquantified ingredient has no raw_name.")
            rows.append(
                {
                    "id": f"nutrition.unquantified_ingredient:{raw_name}",
                    "name": f"Ingredient without a parseable amount: {raw_name}",
                    "current": f"{raw_name}, amount unavailable",
                    "requirement": "state an explicit amount in g or ml",
                }
            )

    if not rows:
        raise ValueError(f"No unmet {domain} quality items were found.")
    return rows


def _exercise_clarification(template: dict[str, str], validation: dict[str, Any], items: list[dict]) -> str:
    """List every relevant location once, without repeating the supplied plan."""
    item_ids = {item["id"] for item in items}
    parsing = validation.get("domain_result", {}).get("exercise_parsing", {})
    grouped: dict[str, list[str]] = {}
    for issue in parsing.get("evidence_issues", []):
        if not item_ids.intersection(issue["affected_score_item_ids"]):
            continue
        line = issue["source_line"]
        location = f"{issue.get('day', 'Exercise section')}, line {line}" if line else issue["source_text"]
        message = issue["message"]
        source = issue["source_text"]
        if source and line:
            message = message.replace(source, "this activity")
        messages = grouped.setdefault(location, [])
        if message not in messages:
            messages.append(message)
    if not grouped:
        return ""
    evidence = "\n".join(f"- {loc}: {' '.join(messages)}" for loc, messages in grouped.items())
    return "\n" + template["exercise_clarification"].format(evidence=evidence) + "\n"


def build_quality_revision_prompt(
    *,
    domain: str,
    user: UserContext,
    section_text: str,
    validation: dict[str, Any],
    additional_unmatched: list[dict[str, Any]] | None = None,
) -> str:
    """Build one prompt from one domain's text and single-domain validation."""

    if domain not in DOMAINS:
        raise ValueError(f"Unknown quality-revision domain: {domain}")
    if not isinstance(section_text, str) or not section_text.strip():
        raise ValueError(f"{domain} section text must not be empty.")
    if not isinstance(validation, dict) or validation.get("domain") != domain:
        raise ValueError(f"Expected a {domain} single-domain validation.")
    if not isinstance(validation.get("quality_score"), dict):
        raise ValueError("Single-domain validation is missing quality_score.")

    items = unmet_items(
        validation, domain, user.evidence.rules_by_id, user.score_context, additional_unmatched,
    )
    template = advisor.prompt_template(f"{domain}_quality")
    shared = advisor.prompt_template("lifestyle")
    if domain == "diet":
        return template["body"].format(
            user_fields=user.fields,
            issues="\n\n".join(shared["issue"].format(**item) for item in items),
            current_plan=section_text.rstrip(),
            diet_output_requirements=shared["diet_output_requirements"],
        )
    return template["body"].format(
        user_fields=user.fields,
        requirements="\n".join(template["requirement"].format(**item) for item in items),
        exercise_clarification=_exercise_clarification(template, validation, items),
        current_plan=section_text.rstrip(),
        exercise_output_requirements=shared["exercise_output_requirements"],
    )
