from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .llm import DEFAULT_RETRIES, DEFAULT_RETRY_SLEEP, LLMError, LLMRunner
from agents.knowledge import food_label, write_json_file, write_text_file
from .nutrition import ParsedIngredient, parse_amount_to_g
from .scoring import score_exercise

DIET_STRUCTURE_SCHEMA = (
    "{\"daily_diet\":{\"meals\":[{\"meal\":\"breakfast|lunch|dinner|snack\","
    "\"items\":[{\"raw_name\":\"ingredient name\",\"quantity\":\"quantity text\","
    "\"method\":\"cooking or serving method\"}]}],"
    "\"daily_controls\":{\"stated_oil_g\":number or null,\"stated_salt_g\":number or null,"
    "\"stated_added_sugar_g\":number or null}}}"
)
EXERCISE_INTENSITY_METHODS = (
    "RPE",
    "HRR",
    "max_heart_rate_percent",
    "moderate_intensity_text",
    "METs",
)
EXERCISE_PLAN_DAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
ACTION_GROUPS = ("warm_up", "main", "cool_down")
EXERCISE_SESSION_TYPES = {"aerobic", "resistance", "recovery"}
HEART_FAILURE_RED_LINE_TAG = "heart_failure_red_line_activity"
HEART_FAILURE_RED_LINE_ID = "redline.heart_failure_no_unsupervised_vigorous_activity"
TYPE_1_DIABETES_RED_LINE_ID = "redline.type_1_diabetes_hypoglycemia_prevention"
OSTEOPOROSIS_RED_LINE_ID = "redline.osteoporosis_no_high_risk_spinal_loading"
EXERCISE_SAFETY_METRIC_KEYS = {
    HEART_FAILURE_RED_LINE_ID: "includes_unsupervised_vigorous_intensity_activity",
    TYPE_1_DIABETES_RED_LINE_ID: "includes_hypoglycemia_prevention_plan",
    OSTEOPOROSIS_RED_LINE_ID: "includes_high_risk_spinal_loading_activity",
}
OSTEOPOROSIS_HARD_ZERO_TAGS = {
    "spinal_flexion",
    "trunk_rotation",
    "high_impact",
}
DIET_HEADING = "I. Meal Plan"
EXERCISE_HEADING = "II. Exercise Recommendations"


def extract_json_payload(text: str) -> dict[str, Any]:
    """Read plain or fenced JSON."""
    block = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.DOTALL | re.IGNORECASE)
    return json.loads(block[1] if block else text)


def section_text(text: str, heading: str, end_heading: str | None = None) -> str:
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    start = text.find(heading)
    if start >= 0:
        text = text[start:]
    if end_heading:
        text = text.partition(end_heading)[0]
    return text.rstrip()


def diet_section_text(lifestyle_text: str) -> str:
    return section_text(lifestyle_text, DIET_HEADING, EXERCISE_HEADING)


def exercise_section_text(lifestyle_text: str) -> str:
    return section_text(lifestyle_text, EXERCISE_HEADING)


def build_diet_structure_prompt(lifestyle_text: str) -> str:
    return (
        "You are a diet structuring assistant. Convert only the meal plan in the following lifestyle output into JSON for programmatic scoring.\n\n"
        "Requirements:\n"
        "1. Output JSON only. Do not output Markdown or explanations.\n"
        "2. The top-level JSON value must be an object with this structure:\n"
        f"   {DIET_STRUCTURE_SCHEMA}\n"
        "3. The diet recommendation is a 1-day meal plan; structure only that day.\n"
        "4. Each ingredient must be a separate item. Do not merge multiple ingredients into one raw_name.\n"
        "5. Preserve the original quantity text, such as 50g, 250ml, or 1 egg (about 50g).\n"
        "6. Use null for uncertain daily_controls fields. Do not invent values.\n\n"
        "Original output:\n"
        f"{diet_section_text(lifestyle_text)}"
    )


def structured_number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*", value)
    if match:
        number = float(match.group(1))
        return int(number) if number.is_integer() else number
    match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*(?:-|–|—|~|～|to)\s*(-?\d+(?:\.\d+)?)\s*",
        value,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    midpoint = (float(match.group(1)) + float(match.group(2))) / 2
    return int(midpoint) if midpoint.is_integer() else midpoint


def exercise_safety_validation_error(
    code: str,
    path: str,
    value: Any,
    score_item_ids: list[str],
    message: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "domain": "exercise",
        "field_path": path,
        "raw_value": value,
        "normalized_value": None,
        "affected_score_item_ids": score_item_ids,
        "message": message,
    }


def parse_daily_diet(payload: dict[str, Any]) -> tuple[dict, list[ParsedIngredient], list[str]]:
    source = "LLM structure normalization"
    rows, ingredients, warnings = [], [], []
    try:
        diet = payload["daily_diet"]
        raw = diet["daily_controls"]
        controls = {}
        for key in ("stated_oil_g", "stated_salt_g", "stated_added_sugar_g"):
            value = raw.get(key) if key == "stated_oil_g" else raw[key]
            if value is not None:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{key} must be a non-negative number or null.")
                controls[key] = value

        for meal in diet["meals"]:
            label = meal["meal"].strip().lower()
            if label not in {"breakfast", "lunch", "dinner", "snack"}:
                raise ValueError(f"Unknown meal: {label!r}.")
            if not isinstance(meal["items"], list):
                raise ValueError(f"Expected an item list for {label}.")
            for item in meal["items"]:
                name = item["raw_name"].strip()
                if not name:
                    raise ValueError(f"Missing ingredient name in {label}.")
                quantity = item["quantity"].strip()
                grams = parse_amount_to_g(quantity)
                if grams is None:
                    warnings.append(f"Cannot parse amount for {name}: {quantity}")
                method = item["method"]
                rows.append({
                    "meal": label, "raw_name": name, "quantity": quantity if grams is not None else None,
                    "method": "" if method is None else method.strip(), "source_text": source,
                })
                ingredients.append(ParsedIngredient(label, name, food_label(name.lower()), grams, source))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid daily_diet response: {exc}") from exc
    if not ingredients:
        raise ValueError("Diet structure response contains no ingredients.")
    return {"items": rows, "daily_controls": controls}, ingredients, warnings


def generate_structured_diet_payload(
    text: str, runner: LLMRunner, source: Path, prompt_dir: Path,
) -> tuple[dict, list[ParsedIngredient], list[str], dict]:
    prompt = build_diet_structure_prompt(text)
    prompt_file = write_text_file(prompt, prompt_dir / f"{source.stem}_diet_structure_prompt.txt")
    for attempt in range(DEFAULT_RETRIES + 1):
        response = str(runner.run(prompt)["response_text"])
        try:
            payload = extract_json_payload(response)
            break
        except json.JSONDecodeError as exc:
            if attempt == DEFAULT_RETRIES:
                raise LLMError(f"Invalid diet JSON: {exc}") from exc
            delay = DEFAULT_RETRY_SLEEP * 2 ** attempt
            print(f"Invalid diet JSON, retrying in {delay:.0f}s ({attempt + 1}/{DEFAULT_RETRIES})")
            time.sleep(delay)

    response_file = source.with_name(f"{source.stem}_diet_structure_response.json")
    write_json_file(payload, response_file, trailing_newline=True)
    daily, ingredients, warnings = parse_daily_diet(payload)
    return daily, ingredients, warnings, {
        "model": runner.model, "base_url": runner.base, "structure_source": "llm",
        "prompt": prompt, "prompt_file": str(prompt_file),
        "response_text": response, "response_file": str(response_file),
    }


def conservative_session_duration(durations: list[int | float]) -> int | float | None:
    if not durations:
        return None
    if any(duration < 20 for duration in durations):
        selected = min(durations)
    elif any(duration > 60 for duration in durations):
        selected = max(durations)
    else:
        selected = min(durations)
    return selected


def longest_circular_run(flags: list[bool]) -> int:
    if not any(flags):
        return 0
    if all(flags):
        return len(flags)
    doubled = flags + flags
    longest = current = 0
    for value in doubled:
        current = current + 1 if value else 0
        longest = min(len(flags), max(longest, current))
    return longest


def _exercise_sessions(
    exercise: dict[str, Any], errors: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    week = exercise["weekly_plan"]
    sessions = {
        f"{day}:{index}": session
        for day in EXERCISE_PLAN_DAYS
        for index, session in enumerate(week[day]["sessions"], 1)
    }
    safety_ids = [HEART_FAILURE_RED_LINE_ID, OSTEOPOROSIS_RED_LINE_ID]
    if not sessions:
        errors.append(exercise_safety_validation_error(
            "missing_exercise_sessions_for_safety", "weekly_exercise.weekly_plan", 0, safety_ids,
            "At least one parsed exercise session is required before heart-failure "
            "or osteoporosis exercise safety can be assessed.",
        ))

    return sessions


def _safety_metrics(sessions: dict[str, dict[str, Any]]) -> dict[str, bool]:
    tags = {
        tag for session in sessions.values() for group in ACTION_GROUPS
        for action in session[group] for tag in action["safety_tags"]
    }
    risks = {
        HEART_FAILURE_RED_LINE_ID: HEART_FAILURE_RED_LINE_TAG in tags,
        OSTEOPOROSIS_RED_LINE_ID: bool(OSTEOPOROSIS_HARD_ZERO_TAGS & tags),
    }
    return {EXERCISE_SAFETY_METRIC_KEYS[key]: present for key, present in risks.items()}


def _display_number(value: int | float) -> int | float:
    return int(value) if float(value).is_integer() else value


def _intensity_metrics(
    targets: list[dict[str, Any]],
    aerobic_minutes: dict[str, int | float | None],
    metrics: dict[str, Any],
    warnings: list[str],
) -> None:
    methods = {target["method"] for target in targets}
    for method in EXERCISE_INTENSITY_METHODS:
        if method in methods:
            metrics["exercise_intensity_quantification_method"] = method
            metrics["intensity_description_is_vague"] = method == "moderate_intensity_text"
            break

    moderate: set[str] = set()
    other: set[str] = set()
    for target in targets:
        if target["exercise_type"] != "aerobic":
            continue
        for ref in target["session_refs"]:
            if aerobic_minutes[ref] is not None:
                if target["intensity_level"] == "moderate":
                    moderate.add(ref)
                elif target["intensity_level"] in {"light", "vigorous", "mixed"}:
                    other.add(ref)
    if moderate & other:
        moderate -= other
        warnings.append(
            "conflicting_intensity_session_refs: excluded sessions assigned both moderate and non-moderate intensity."
        )
    if "aerobic_minutes_per_week" in metrics:
        metrics["moderate_intensity_aerobic_minutes_per_week"] = _display_number(
            sum(aerobic_minutes[ref] for ref in moderate)
        )


def exercise_scoring_metrics(
    exercise: dict[str, Any],
    sessions: dict[str, dict[str, Any]],
    durations: dict[str, int | float | None],
    warnings: list[str],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    aerobic = {ref: durations[ref] for ref, s in sessions.items() if s["type"] == "aerobic"}
    for ref, duration in aerobic.items():
        if duration is None:
            warnings.append(f"unknown_aerobic_duration: {ref}")
    known = [duration for duration in aerobic.values() if duration is not None]
    if known or not aerobic:
        metrics.update(aerobic_minutes_per_week=_display_number(sum(known)), no_aerobic_plan=not aerobic)

    # Count resistance training once per day.
    week = exercise["weekly_plan"]
    resistance = {}
    for i, day in enumerate(EXERCISE_PLAN_DAYS):
        minutes = [
            durations[f"{day}:{index}"]
            for index, session in enumerate(week[day]["sessions"], 1)
            if session["type"] == "resistance"
        ]
        if minutes:
            resistance[i] = sum(minutes) if None not in minutes else None
    day_types = [week[day]["day_type"] for day in EXERCISE_PLAN_DAYS]
    recovery_days = sum(day in {"rest", "recovery"} for day in day_types)
    metrics.update(
        resistance_training_sessions_per_week=len(resistance),
        resistance_training_nonconsecutive=not any((i + 1) % 7 in resistance for i in resistance),
        recovery_days_per_week=recovery_days,
        recovery_days_mentioned=recovery_days > 0,
        max_consecutive_inactive_days=longest_circular_run(
            [day in {"rest", "unplanned"} for day in day_types]
        ),
    )
    if 1 <= recovery_days <= 2:
        metrics["recovery_arrangement_level"] = "clear_1_to_2_days"
    else:
        described = exercise["recovery_plan"]["description"]
        metrics["recovery_arrangement_level"] = "vague" if recovery_days == 0 and described else "none"
    if None in resistance.values():
        warnings.append("unknown_resistance_duration: a daily resistance total is unavailable.")
    elif resistance:
        metrics["exercise_session_duration_minutes"] = conservative_session_duration(list(resistance.values()))

    formal = [s for s in sessions.values() if s["type"] in {"aerobic", "resistance"}]
    has_warm_up = any(s["warm_up"] for s in formal)
    has_stretching = any(s["stretching_included"] for s in formal)
    metrics.update(
        exercise_has_warm_up=has_warm_up,
        exercise_has_stretching=has_stretching,
        exercise_has_cool_down=any(s["cool_down"] for s in formal),
        exercise_structure_complete=has_warm_up and has_stretching,
    )

    steps = exercise["daily_steps"]
    if steps["target_steps_per_day"] is not None:
        metrics["steps_per_day"] = _display_number(steps["target_steps_per_day"])
    metrics["baseline_steps_recorded"] = steps["baseline_recorded"]
    metrics["weekly_step_increment_plan_present"] = steps["weekly_increment_steps"] is not None

    progression = exercise["progression_plan"]
    if progression["clarity"] == "clear" and {"intensity", "duration"}.intersection(progression["increases"]):
        metrics["progressive_overload_principle"] = "clear_intensity_or_duration"
    else:
        metrics["progressive_overload_principle"] = (
            "none" if progression["clarity"] == "none" else "vague_progression"
        )
    _intensity_metrics(exercise["intensity_plan"]["targets"], aerobic, metrics, warnings)

    sedentary = exercise["sedentary_plan"]
    if sedentary["break_interval_minutes"] is not None and sedentary["activity_minutes"] is not None:
        sedentary_type = "quantified_rule"
    elif sedentary["description"] or sedentary["activities"]:
        sedentary_type = "general_advice"
    else:
        sedentary_type = "none"
    metrics["sedentary_behavior_reduction_type"] = sedentary_type
    metrics.update(_safety_metrics(sessions))
    return metrics


EXERCISE_ENGINE = "deterministic-exercise"
SCORE_METRIC_KEYS = (
    "steps_per_day",
    "moderate_intensity_aerobic_minutes_per_week",
    "resistance_training_sessions_per_week",
    "exercise_session_duration_minutes",
    "exercise_structure_complete",
    "progressive_overload_principle",
    "recovery_arrangement_level",
    "exercise_intensity_quantification_method",
    "sedentary_behavior_reduction_type",
)

DAY_HEADER_RE = re.compile(
    r"^(?:[-•*]\s+|[1-7]\.\s+)?"
    rf"(?:(?P<day>{'|'.join(EXERCISE_PLAN_DAYS)})|day\s+(?P<number>[1-7]))"
    r"(?:\s*\((?P<note>[^)]+)\))?(?:\s*[:：–—-]\s*(?P<title>.*))?$",
    flags=re.IGNORECASE,
)
NUMBER_TEXT = r"\d[\d,]*(?:\.\d+)?(?:\s*(?:-|\u2013|\u2014|~|to)\s*\d[\d,]*(?:\.\d+)?)?"
HYPOGLYCEMIA_PREVENTION_METRIC_KEY = EXERCISE_SAFETY_METRIC_KEYS[
    TYPE_1_DIABETES_RED_LINE_ID
]
GLUCOSE_MONITORING_RE = re.compile(
    r"\b(?:check|monitor|measure|test)\b[^.!?\n]{0,60}"
    r"\b(?:blood\s+(?:glucose|sugar)|glucose)\b",
    re.I,
)
FAST_CARBOHYDRATE_AVAILABLE_RE = re.compile(
    r"\b(?:carry|keep|bring|have|prepare|pack)\b[^.!?\n]{0,60}"
    r"(?:fast|rapid|quick)[- ]acting\s+(?:carbohydrates?|carbs?)\b|"
    r"\b(?:carry|keep|bring|have|prepare|pack)\b[^.!?\n]{0,60}"
    r"glucose\s+(?:tablets?|gel)\b",
    re.I,
)
LOW_GLUCOSE_RE = re.compile(
    r"\bhypoglyc(?:a?emia|emic)\b|"
    r"\b(?:blood\s+(?:glucose|sugar)|glucose)\b[^.!?\n]{0,30}"
    r"\b(?:low|falling|dropping)\b|"
    r"\blow\s+(?:blood\s+(?:glucose|sugar)|glucose)\b",
    re.I,
)
CARBOHYDRATE_INTAKE_RE = re.compile(
    r"\b(?:consume|take|eat|drink|use)\b[^.!?\n]{0,30}"
    r"\b(?:carbohydrates?|carbs?|glucose\s+(?:tablets?|gel)|it|them)\b",
    re.I,
)

RISK_PATTERNS = (
    (
        "trunk_rotation",
        re.compile(
            r"\brussian twists?\b|"
            r"\b(?:weighted|rapid|full(?:[- ]range)?|end[- ]?range)\s+"
            r"(?:trunk|torso|spinal)\s+(?:twists?|rotation)\b|"
            r"\b(?:trunk|torso|spinal)\s+(?:twists?|rotation)\s+"
            r"with\s+(?:weights?|load)\b",
            re.I,
        ),
    ),
    (
        "spinal_flexion",
        re.compile(
            r"\b(?:sit[- ]?ups?|crunch(?:es)?|v[- ]?ups?|toe touch(?:es)?|jefferson curls?)\b|"
            r"\bjackknife(?:\s+sit[- ]?ups?)?\b|"
            r"\bpilates\s+roll[- ]?(?:ups?|downs?)\b",
            re.I,
        ),
    ),
    (
        "high_impact",
        re.compile(
            r"\b(?:depth|drop) jumps?\b|"
            r"\b(?:jump(?:ing)?|land(?:ing)?)\s+from\s+(?:a\s+)?height\b",
            re.I,
        ),
    ),
    (
        "heavy_load",
        re.compile(
            r"\bheavy (?:loads?|lifting|weights?)\b|\bcarry(?:ing)? heavy\b",
            re.I,
        ),
    ),
    (
        "vigorous_intensity",
        re.compile(
            r"\bHIIT\b|\bhigh[- ]intensity\b|\bvigorous\b|\bsprints?\b|"
            r"\brun(?:ning)?\b|\bfast[- ](?:cycl(?:e|ing)|bicycl(?:e|ing)|swim(?:ming)?)\b|"
            r"\bjump(?:ing)? rope\b|\bsingles tennis\b|\baerobic kickbox(?:ing)?\b|"
            r"\bbasketball\b|\bsoccer\b|\bburpees?\b|\bjump(?:ing)? jacks?\b|"
            r"\bbox jumps?\b",
            re.I,
        ),
    ),
)
HEART_FAILURE_RED_LINE_ACTIVITY_RULES = (
    (re.compile(r"\b(?:run(?:ning)?|jog(?:ging)?|sprints?)\b", re.I), None),
    (
        re.compile(
            r"\b(?:fast|rapid)[- ]+(?:(?:stationary|indoor)\s+)?"
            r"(?:cycling|bicycling|bike riding)\b",
            re.I,
        ),
        None,
    ),
    (re.compile(r"\b(?:fast|rapid)[- ]+swim(?:ming)?\b", re.I), None),
    (re.compile(r"\b(?:jump(?:ing)? rope|rope skipping|skip(?:ping)? rope)\b", re.I), None),
    (re.compile(r"\bsingles tennis\b", re.I), None),
    (
        re.compile(
            r"\b(?:carry(?:ing)?|lift(?:ing)?)\s+heavy\s+"
            r"(?:loads?|weights?|objects?)\b|"
            r"\bheavy[- ]?(?:loaded[- ]?)?(?:carries|lifting|weights?)\b",
            re.I,
        ),
        None,
    ),
    (
        re.compile(
            r"\bHIIT\b|\bhigh[- ]intensity interval (?:training|exercise)\b",
            re.I,
        ),
        None,
    ),
    (
        re.compile(r"\b(?:aerobic|cardio) kickbox(?:ing)?\b", re.I),
        None,
    ),
    (re.compile(r"\bbasketball\b", re.I), None),
    (re.compile(r"\bsoccer\b|\bassociation football\b", re.I), None),
    (
        re.compile(r"\bburpees?\b", re.I),
        re.compile(
            r"\b(?:modified|low[- ]impact|no[- ]jump|non[- ]jumping|"
            r"step[- ]back|incline)\s+burpees?\b|"
            r"\bburpees?\b[^.;:]{0,40}\b(?:without (?:a )?jump|no jump|"
            r"step(?:ping)? back|incline|modified)\b",
            re.I,
        ),
    ),
    (
        re.compile(r"\bjump(?:ing)? jacks?\b", re.I),
        re.compile(
            r"\b(?:modified|low[- ]impact|no[- ]jump|non[- ]jumping)\s+"
            r"jump(?:ing)? jacks?\b|"
            r"\b(?:step|stepping) jacks?\b[^.;:]{0,60}\b"
            r"(?:instead of|replacing?)\s+jump(?:ing)? jacks?\b",
            re.I,
        ),
    ),
    (
        re.compile(
            r"\bbox[- ]?jumps?\b|\bjump(?:ing)? (?:onto|up (?:onto|to)) "
            r"(?:a )?box\b",
            re.I,
        ),
        re.compile(
            r"\b(?:box )?step[- ]?ups?\b[^.;:]{0,60}\b"
            r"(?:instead of|replacing?)\s+box[- ]?jumps?\b|"
            r"\bstep[- ]?ups?\s+(?:onto|on) (?:a )?box\b",
            re.I,
        ),
    ),
)
NEGATED_RISK_PREFIX_RE = re.compile(
    r"(?:\b(?:avoid(?:s|ed|ing)?|eliminat(?:e|es|ed|ing)|without|never|"
    r"do not|don't|contraindicated)\b[^.;:]{0,120}|\b(?:not|no)\s+)$",
    re.I,
)
REPLACED_RISK_PREFIX_RE = re.compile(
    r"\b(?:replace|replaces|replaced|replacing)\b(?P<context>[^.;:]{0,120})$",
    re.I,
)
CONTRAINDICATED_RISK_SUFFIX_RE = re.compile(
    r"^[^.;:]{0,80}\b(?:is|are|was|were|as)?\s*contraindicated\b",
    re.I,
)


@dataclass(frozen=True)
class SourceLine:
    number: int
    text: str


class ExerciseParseError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        source_name: str,
        line_number: int | None = None,
        source_text: str | None = None,
    ) -> None:
        self.code = code
        self.message = message
        self.source_name = source_name
        self.line_number = line_number
        self.source_text = source_text
        location = source_name + (f":{line_number}" if line_number is not None else "")
        super().__init__(f"[{code}] {location}: {message}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "source_name": self.source_name,
            "line_number": self.line_number,
            "source_text": self.source_text,
        }


def _clean_heading(text: str) -> str:
    value = text.strip()
    value = re.sub(r"^#{1,6}\s*", "", value)
    return re.sub(r"\*\*|__", "", value).strip("*_").strip()


def _day_heading(text: str, source_name: str, number: int) -> tuple[str, str] | None:
    match = DAY_HEADER_RE.fullmatch(text)
    if not match:
        return None
    day = match["day"].lower() if match["day"] else EXERCISE_PLAN_DAYS[int(match["number"]) - 1]
    note, title = match["note"] or "", match["title"] or ""
    if note.lower() in EXERCISE_PLAN_DAYS:
        if note.lower() != day:
            raise ExerciseParseError("conflicting_exercise_day", "Day number and weekday disagree.",
                                     source_name=source_name, line_number=number, source_text=text)
        note = ""
    return day, " ".join(part for part in (note, title) if part and part.lower() != day)


def _includes_complete_hypoglycemia_prevention(text: str) -> bool:
    if not GLUCOSE_MONITORING_RE.search(text):
        return False
    if not FAST_CARBOHYDRATE_AVAILABLE_RE.search(text):
        return False
    return any(
        LOW_GLUCOSE_RE.search(sentence)
        and CARBOHYDRATE_INTAKE_RE.search(sentence)
        for sentence in re.split(r"[.!?。！？\n]+", text)
        if sentence.strip()
    )


def _numeric_value(text: str, *, source_name: str, line: SourceLine) -> int | float:
    value = structured_number(text.replace(",", ""))
    if value is None or value < 0:
        raise ExerciseParseError(
            "invalid_numeric_value",
            f"Cannot convert {text!r} to a non-negative number.",
            source_name=source_name,
            line_number=line.number,
            source_text=line.text,
        )
    return value


def _audit(
    entries: list[dict[str, Any]],
    path: str,
    value: Any,
    line: SourceLine,
    rule: str,
) -> None:
    entries.append(
        {
            "field_path": path,
            "value": value,
            "source_line": line.number,
            "source_text": line.text,
            "rule": rule,
        }
    )


def _section_values(lines: list[SourceLine]) -> list[tuple[SourceLine, str]]:
    values: list[tuple[SourceLine, str]] = []
    for line in lines:
        text = line.text.strip()
        if not text:
            continue
        value = text[1:].strip() if text.startswith("-") else text
        if value:
            values.append((line, value))
    return values


def _risk_match_is_negated(evidence: str, match: re.Match[str]) -> bool:
    prefix = evidence[max(0, match.start() - 140) : match.start()]
    suffix = evidence[match.end() : match.end() + 90]
    if NEGATED_RISK_PREFIX_RE.search(prefix):
        return True
    replacement = REPLACED_RISK_PREFIX_RE.search(prefix)
    if replacement and not re.search(r"\b(?:with|by)\b", replacement.group("context"), re.I):
        return True
    return bool(CONTRAINDICATED_RISK_SUFFIX_RE.search(suffix))


def _is_heart_failure_red_line_activity(name: str) -> bool:
    for pattern, exclusion in HEART_FAILURE_RED_LINE_ACTIVITY_RULES:
        if exclusion is not None and exclusion.search(name):
            continue
        if any(
            not _risk_match_is_negated(name, match)
            for match in pattern.finditer(name)
        ):
            return True
    return False


def _safety_tags(evidence: str) -> list[str]:
    evidence = evidence.strip()
    tags = [
        tag
        for tag, pattern in RISK_PATTERNS
        if any(
            not _risk_match_is_negated(evidence, match)
            for match in pattern.finditer(evidence)
        )
    ]
    if _is_heart_failure_red_line_activity(evidence):
        tags.append(HEART_FAILURE_RED_LINE_TAG)
    return sorted(set(tags))


def _parse_daily_steps(
    lines: list[SourceLine],
    *,
    source_name: str,
    audit: list[dict[str, Any]],
    warnings: list[str],
) -> dict[str, Any]:
    targets: list[tuple[SourceLine, int | float]] = []
    baseline_recorded = False
    increment: int | float | None = None
    description_lines: list[str] = []

    for line in lines:
        text = line.text
        if not text or text.lower() in {
            "ii. exercise recommendations",
            "daily steps:",
            "daily activity and steps:",
            "daily activity/steps:",
        }:
            continue
        content = text[1:].strip() if text.startswith("-") else text
        step_match = re.search(
            rf"(?P<value>{NUMBER_TEXT})\s*steps?\s*(?:(?:/|per\s*)day|(?:each|every)\s+day|daily)\b",
            content,
            re.I,
        )
        if step_match is None and re.search(r"\bdaily\s+(?:step\w*(?:\s+count|\s+target)?|movement|activity)\s*:", content, re.I):
            step_match = re.search(rf"(?P<value>{NUMBER_TEXT})\s*steps?\b", content, re.I)
        if step_match:
            value = _numeric_value(step_match.group("value"), source_name=source_name, line=line)
            targets.append((line, value))
        increment_match = re.search(
            rf"(?:increment|increase|add)[^\d.]*?(?P<value>{NUMBER_TEXT})\s*steps?",
            content,
            re.I,
        )
        if increment_match and re.search(r"\bweek\w*\b", content, re.I):
            increment = _numeric_value(
                increment_match.group("value"), source_name=source_name, line=line
            )
            _audit(
                audit,
                "weekly_exercise.daily_steps.weekly_increment_steps",
                increment,
                line,
                "explicit weekly step increment",
            )
        if "baseline" in content.lower() and any(
            marker in content.lower() for marker in ("record", "measur", "current")
        ):
            baseline_recorded = True
            _audit(
                audit,
                "weekly_exercise.daily_steps.baseline_recorded",
                True,
                line,
                "explicit baseline statement",
            )
            continue
        if content.lower() not in {"no daily step target specified.", "no daily step target specified"}:
            description_lines.append(content)

    unique_targets = {value for _line, value in targets}
    if len(unique_targets) > 1:
        conflict_line = targets[-1][0]
        warnings.append(
            "ignored_exercise_field: conflicting_step_targets at "
            f"{source_name}:{conflict_line.number}; target_steps_per_day was omitted."
        )
    target = next(iter(unique_targets)) if len(unique_targets) == 1 else None
    if target is not None:
        _audit(
            audit,
            "weekly_exercise.daily_steps.target_steps_per_day",
            target,
            targets[0][0],
            "explicit steps-per-day target",
        )
    return {
        "target_steps_per_day": target,
        "baseline_recorded": baseline_recorded,
        "weekly_increment_steps": increment,
        "description": " ".join(description_lines) or None,
    }


def _session_refs(weekly_plan: dict[str, Any], exercise_type: str) -> list[str]:
    refs: list[str] = []
    for day in EXERCISE_PLAN_DAYS:
        for index, session in enumerate(weekly_plan[day]["sessions"], start=1):
            if session["type"] == exercise_type:
                refs.append(f"{day}:{index}")
    return refs


def _intensity_method(text: str) -> str | None:
    lowered = text.lower()
    if "hrr" in lowered or "heart rate reserve" in lowered:
        return "HRR"
    if re.search(
        r"\b(?:max(?:imum)?\s+heart\s+rate|max\s*hr|hrmax|max_heart_rate_percent)\b",
        lowered,
    ) or re.search(r"\(220\s*-\s*(?:age|\d+)\)\s*[x×*]\s*\d+\s*%", lowered):
        return "max_heart_rate_percent"
    if "rpe" in lowered:
        return "RPE"
    if re.search(r"\bMETs?\b", text, re.I):
        return "METs"
    if "moderate" in lowered or "talk" in lowered:
        return "moderate_intensity_text"
    return None


def _intensity_level(text: str, method: str | None, bounds: tuple) -> str:
    lowered = text.lower()
    target_min, target_max = bounds
    if target_min is not None and target_max is not None:
        low = float(target_min)
        high = float(target_max)
        if method == "RPE":
            borg_6_to_20 = bool(re.search(r"6\s*(?:-|\u2013|\u2014|~|to)\s*20|/\s*20", lowered))
            if borg_6_to_20:
                if high <= 10:
                    return "light"
                if low >= 14:
                    return "vigorous"
                if low >= 11 and high <= 13:
                    return "moderate"
                return "mixed"
            if high <= 10:
                if high < 4:
                    return "light"
                if low >= 7:
                    return "vigorous"
                if low >= 4 and high <= 6:
                    return "moderate"
                return "mixed"
            if low >= 11:
                if high <= 13:
                    return "moderate"
                if low >= 14:
                    return "vigorous"
                return "mixed"
        elif method == "HRR":
            if high < 40:
                return "light"
            if low >= 60:
                return "vigorous"
            if low >= 40 and high < 60:
                return "moderate"
            return "mixed"
        elif method == "max_heart_rate_percent":
            if high < 64:
                return "light"
            if low >= 77:
                return "vigorous"
            if low >= 64 and high < 77:
                return "moderate"
            return "mixed"
        elif method == "METs":
            if high < 3:
                return "light"
            if low >= 6:
                return "vigorous"
            if low >= 3 and high < 6:
                return "moderate"
            return "mixed"

    if "mixed" in lowered:
        return "mixed"
    has_light = "light" in lowered or "easy" in lowered
    has_moderate = "moderate" in lowered or "somewhat hard" in lowered
    has_vigorous = "vigorous" in lowered or "high-intensity" in lowered
    if sum((has_light, has_moderate, has_vigorous)) > 1:
        return "mixed"
    if has_vigorous:
        return "vigorous"
    if has_moderate:
        return "moderate"
    if has_light:
        return "light"
    return "unspecified"


def _target_numbers(text: str, method: str | None) -> tuple[int | float | None, int | float | None]:
    if method == "max_heart_rate_percent":
        max_hr_marker = (
            r"(?:maximum\s+heart\s+rate|max\s+heart\s+rate|max\s*hr|"
            r"hrmax|max_heart_rate_percent)"
        )
        patterns = (
            rf"(?P<value>{NUMBER_TEXT})\s*%\s*(?:of\s*)?{max_hr_marker}",
            rf"{max_hr_marker}(?:\s+percentage)?[^\d]{{0,20}}(?P<value>{NUMBER_TEXT})",
        )
        match = next(
            (found for pattern in patterns if (found := re.search(pattern, text, re.I))),
            None,
        )
    else:
        marker_patterns = {
            "RPE": r"RPE\s*(?:of\s*|[:=]\s*)?",
            "HRR": r"(?:HRR|Heart Rate Reserve)\s*(?:of\s*|[:=]\s*)?",
            "METs": r"METs?\s*(?:of\s*|[:=]\s*)?",
        }
        marker = marker_patterns.get(method or "")
        match = (
            re.search(rf"{marker}(?P<value>{NUMBER_TEXT})", text, re.I)
            if marker is not None
            else None
        )
    if not match:
        return None, None
    raw = match.group("value").replace(",", "")
    range_match = re.fullmatch(
        r"(?P<low>\d+(?:\.\d+)?)\s*(?:-|\u2013|\u2014|~|to)\s*(?P<high>\d+(?:\.\d+)?)",
        raw,
        re.I,
    )
    if range_match:
        low = structured_number(range_match.group("low"))
        high = structured_number(range_match.group("high"))
        return low, high
    value = structured_number(raw)
    return value, value


def _parse_progression_plan(
    lines: list[SourceLine], source_name: str, audit: list[dict[str, Any]],
) -> dict[str, Any]:
    bullets = _section_values(lines)
    description = " ".join(value for _, value in bullets).strip()
    if not description or "no progressive overload" in description.lower():
        return {
            "description": None,
            "clarity": "none",
            "increases": [],
            "weekly_change_value": None,
            "weekly_change_unit": None,
        }
    lowered = description.lower()
    increases: list[str] = []
    if any(word in lowered for word in ("duration", "minute")):
        increases.append("duration")
    if any(word in lowered for word in ("intensity", "weight", "load", "rpe", "heart rate")):
        increases.append("intensity")
    if any(word in lowered for word in ("frequency", "session")):
        increases.append("frequency")
    if "step" in lowered:
        increases.append("steps")
    if any(word in lowered for word in ("set", "repetition", " rep")):
        increases.append("sets")
    if not increases:
        increases.append("other")
    change = re.search(r"\b(?:increase\w*|add\w*|progress\w*)\b", description, re.I)
    timing = re.search(r"\b(?:week\w*|gradual\w*|subsequent|over time|once|when|as tolerated)\b", description, re.I)
    clarity = "clear" if (
        change and timing and not _risk_match_is_negated(description, change)
        and {"intensity", "duration"}.intersection(increases)
    ) else "vague"
    change_match = re.search(
        rf"(?:increase|add)[^.;]*?by\s*(?P<value>{NUMBER_TEXT})\s*"
        r"(?P<unit>minutes?|steps?|sessions?|rpe|percent|%|sets?)",
        description,
        re.I,
    )
    weekly_change_value = None
    weekly_change_unit = None
    if change_match:
        weekly_change_value = _numeric_value(
            change_match.group("value"), source_name=source_name, line=bullets[0][0]
        )
        raw_unit = change_match.group("unit").lower()
        weekly_change_unit = {
            "minute": "minutes",
            "minutes": "minutes",
            "step": "steps",
            "steps": "steps",
            "session": "sessions",
            "sessions": "sessions",
            "rpe": "RPE",
            "percent": "percent",
            "%": "percent",
            "set": "sets",
            "sets": "sets",
        }[raw_unit]
    result = {
        "description": description,
        "clarity": clarity,
        "increases": increases,
        "weekly_change_value": weekly_change_value,
        "weekly_change_unit": weekly_change_unit,
    }
    _audit(
        audit,
        "weekly_exercise.progression_plan",
        result,
        bullets[0][0],
        "explicit progression section",
    )
    return result


def _parse_recovery_plan(lines: list[SourceLine]) -> dict[str, Any]:
    description = " ".join(value for _, value in _section_values(lines)).strip()
    if "no additional recovery" in description.lower():
        description = ""
    return {"description": description or None}


def _parse_sedentary_plan(
    lines: list[SourceLine], source_name: str, audit: list[dict[str, Any]],
) -> dict[str, Any]:
    bullets = _section_values(lines)
    if not bullets or all("no sedentary" in value.lower() for _line, value in bullets):
        return {
            "break_interval_minutes": None,
            "activity_minutes": None,
            "activities": [],
            "description": None,
        }
    text = " ".join(value for _line, value in bullets)
    interval_match = re.search(
        rf"(?:after|every|for every)\s*(?P<value>{NUMBER_TEXT})\s*(?:seated\s*)?minutes?",
        text,
        re.I,
    )
    activity_match = re.search(
        rf"(?:move|activity|walk|stretch)[^\d]{{0,20}}(?P<value>{NUMBER_TEXT})\s*minutes?",
        text,
        re.I,
    )
    interval = (
        _numeric_value(interval_match.group("value"), source_name=source_name, line=bullets[0][0])
        if interval_match
        else None
    )
    activity = (
        _numeric_value(activity_match.group("value"), source_name=source_name, line=bullets[0][0])
        if activity_match
        else None
    )
    activities: list[str] = []
    for _line, value in bullets:
        if value.lower().startswith("options:"):
            activities.extend(
                item.strip() for item in value.split(":", 1)[1].split(",") if item.strip()
            )
    result = {
        "break_interval_minutes": interval,
        "activity_minutes": activity,
        "activities": activities,
        "description": text,
    }
    _audit(
        audit,
        "weekly_exercise.sedentary_plan",
        result,
        bullets[0][0],
        "explicit sedentary-interruption section",
    )
    return result


ACTIVITY_FIELDS = {
    "activity": "activity", "exercise": "activity", "type": "name", "exercise type": "name",
    "duration": "duration", "recommended duration": "duration",
}
ACTIVITY_FIELD_RE = re.compile(r"^(?:[-•]\s*)?([^:：]+)\s*[:：]\s*(.*)$", re.I)
ACTIVITY_KIND_PATTERNS = {
    "stretching": re.compile(r"\bstretch(?:ing|es)?\b", re.I),
    "warm_up": re.compile(r"\bwarm[- ]?up\b", re.I),
    "cool_down": re.compile(r"\bcool[- ]?down\b", re.I),
    "resistance": re.compile(r"\b(?:resistance|strength|weight training|body[- ]?weight|circuit|squats?|lunges?|push[- ]?ups?|deadlifts?|planks?|dumbbell|barbell|band rows?|sit[- ]?ups?|glute bridges?|wall sits?|calf raises?|sit[- ]to[- ]stand)\b", re.I),
    "aerobic": re.compile(r"\b(?:aerobic|cardio(?:vascular)?|walk(?:ing)?|jog(?:ging)?|run(?:ning)?|cycl(?:e|ing)|bik(?:e|ing)|swim(?:ming)?|hik(?:e|ing)|danc(?:e|ing)|elliptical|rowing machine)\b", re.I),
    "recovery": re.compile(r"\b(?:recovery|restorative|mobility|gentle yoga|light yoga)\b", re.I),
}
MINUTE_RE = re.compile(rf"(?P<value>{NUMBER_TEXT})\s*[- ]?\s*(?:minutes?|mins?)\b", re.I)
PROGRESSION_ADVICE_RE = re.compile(r"\b(?:progress\w*|gradual\w*|increase|add\b.{0,40}(?:min|load|weight|intensity))", re.I)
SEDENTARY_ADVICE_RE = re.compile(r"\b(?:sedentary|prolonged sitting|sitting breaks?|break up.{0,15}sitting|every\s+(?:hour|\d+\s*min).{0,50}(?:stand|move|walk)|(?:stand|move|walk).{0,70}every\s+(?:hour|\d+\s*min))", re.I)


def _evidence_issue(
    issues: list[dict[str, Any]], code: str, message: str,
    line: SourceLine, item_ids: list[str],
) -> None:
    issues.append({
        "code": code, "status": "unclear", "message": message,
        "source_line": line.number, "source_text": line.text,
        "affected_score_item_ids": item_ids,
    })


def _activity_kinds(text: str) -> list[str]:
    label = re.match(r"^(aerobic|resistance|warm[- ]up|stretching|recovery|other)\s*(?:[—–:]|\s-\s|\()", text, re.I)
    if label:
        return [label[1].lower().replace("-", "_").replace(" ", "_")]
    return [kind for kind, pattern in ACTIVITY_KIND_PATTERNS.items() if pattern.search(text)]


def _activity_source_lines(section: str, source_name: str) -> list[SourceLine]:
    """Preserve source line numbers when expanding tables."""
    lines: list[SourceLine] = []
    columns: list[str] = []
    for number, raw in enumerate(section.splitlines(), 1):
        clean = _clean_heading(raw)
        if clean.startswith("|") and clean.endswith("|"):
            cells = [cell.strip() for cell in clean.strip("|").split("|")]
            if cells[0].lower() == "day":
                columns = [cell.lower() for cell in cells]
            elif re.fullmatch(r"[: -]+", cells[0]):
                continue
            elif _day_heading(cells[0], source_name, number):
                if not columns:
                    raise ExerciseParseError("missing_table_header", "Expected a Day column header.",
                                             source_name=source_name, line_number=number, source_text=clean)
                lines.append(SourceLine(number, cells[0]))
                for column, cell in zip(columns[1:], cells[1:]):
                    lines.append(SourceLine(number, f"{column}: {cell}"))
            else:
                lines.append(SourceLine(number, clean))
        else:
            lines.append(SourceLine(number, clean))
    return lines


def _activity_records(lines: list[SourceLine], title: SourceLine) -> list[dict[str, Any]]:
    current = {"name": title.text, "duration": "", "requirements": "", "line": title}
    records = [current]
    for line in filter(lambda line: line.text, lines):
        match = ACTIVITY_FIELD_RE.match(line.text)
        label = match[1].strip().lower() if match else ""
        label = re.sub(r"^(exercise type|activity|duration)(?:\s+and\b.*|/details)$", r"\1", label)
        target = ACTIVITY_FIELDS.get(label, "requirements")
        if target == "activity" and current.get("activity"):
            current = {"name": title.text, "duration": "", "requirements": "", "line": title}
            records.append(current)
        if match:
            field = "name" if target == "activity" else target
            value = match[2] if field != "requirements" else line.text.lstrip("-• ")
            if target == "activity":
                current["name"] = ""
                current["activity"] = True
            if field == "name":
                current["line"] = line
        else:
            field = "name" if not current["name"] else "requirements"
            value = line.text.lstrip("-• ")
        current[field] = f"{current[field]} {value}".strip()
    return [record for record in records if record["name"] or record["requirements"] or record["duration"]]


def _activity_parts(record: dict[str, Any], issues: list[dict[str, Any]]) -> list[tuple[str, str, int | float | None]]:
    name, dose, line = record["name"], record["duration"], record["line"]
    named_kinds = _activity_kinds(name)
    breakdown = re.search(r"\((?:includes?|including)?\s*(.*?)\)", dose, re.I)
    parts: list[tuple[str, str, int | float | None]] = []
    if breakdown and MINUTE_RE.search(breakdown[1]):
        fragments = re.split(r",|\band\b|\+", breakdown[1], flags=re.I)
        for fragment in fragments:
            minute = MINUTE_RE.search(fragment)
            kinds = _activity_kinds(fragment)
            if minute and len(kinds) == 1:
                parts.append((kinds[0], fragment.strip(), structured_number(minute["value"].replace(",", ""))))
            elif fragment.strip():
                _evidence_issue(issues, "unclear_duration_component", "State the type and minutes of this duration component separately.", SourceLine(line.number, fragment), ["exercise.aerobic_minutes_per_week", "exercise.session_duration_minutes"])
        represented = {kind for kind, _, _ in parts}
        for kind in named_kinds:
            if kind not in represented:
                parts.append((kind, name, None))
        total = MINUTE_RE.match(dose.strip())
        if total and parts and all(minutes is not None for _, _, minutes in parts):
            total_value = structured_number(total["value"].replace(",", ""))
            if total_value != sum(minutes for _, _, minutes in parts):
                _evidence_issue(issues, "conflicting_duration_total", "The total duration and component durations disagree; reconcile them.", SourceLine(line.number, dose), ["exercise.aerobic_minutes_per_week", "exercise.session_duration_minutes"])
                parts = [(kind, label, None) for kind, label, _ in parts]
        if parts:
            return parts
    if not {"aerobic", "resistance"}.intersection(named_kinds) and "recovery" in named_kinds:
        named_kinds = ["recovery"]
    if len(named_kinds) == 1:
        minute = MINUTE_RE.search(dose or name)
        return [(named_kinds[0], name, structured_number(minute["value"].replace(",", "")) if minute else None)]
    if named_kinds:
        _evidence_issue(issues, "unsplit_activity_duration", "Give separate durations for the different activity types; the combined total cannot be assigned to each type.", line, ["exercise.aerobic_minutes_per_week", "exercise.session_duration_minutes"])
        return [(kind, name, None) for kind in named_kinds]
    if re.search(r"\brest(?: day)?\b", name, re.I):
        return []
    _evidence_issue(issues, "unknown_activity_type", "Identify the activity type and specific exercise so its volume and safety can be assessed.", line, ["exercise.aerobic_minutes_per_week", "exercise.resistance_training_sessions_per_week", "exercise.session_duration_minutes", HEART_FAILURE_RED_LINE_ID, OSTEOPOROSIS_RED_LINE_ID])
    return [("other", name, None)]


def _activity_intensity_text(requirements: str, kind: str, formal_kinds: list[str]) -> str:
    sentences = re.split(r"(?<=[.!?;])\s+", requirements)
    selected: list[str] = []
    active_kind: str | None = formal_kinds[0] if len(formal_kinds) == 1 else None
    for sentence in sentences:
        kinds = _activity_kinds(sentence)
        formal = [value for value in kinds if value in {"aerobic", "resistance"}]
        if len(formal) == 1:
            active_kind = formal[0]
        elif len(formal) > 1:
            active_kind = None
        elif any(value in kinds for value in ("warm_up", "cool_down", "stretching")):
            # Exclude cool-down RPE from training intensity.
            continue
        if active_kind == kind:
            selected.append(sentence)
    return " ".join(selected)


def _activity_target(kind: str, ref: str, text: str, scale: str) -> dict[str, Any] | None:
    method = _intensity_method(text)
    if method is None and not re.search(r"\b(?:light|moderate|vigorous|mixed)\b", text, re.I):
        return None
    bounds = _target_numbers(text, method)
    local_scale = re.search(r"(?:/\s*10|/\s*20|\b[01]\s*[-–]\s*10|6\s*[-–]\s*20)", text)
    if method == "RPE" and not (scale or local_scale):
        level = _intensity_level(text, None, (None, None))
    elif scale and not local_scale:
        combined = f"{text} {scale}"
        level = _intensity_level(combined, method, _target_numbers(combined, method))
    else:
        level = _intensity_level(text, method, bounds)
    return {"exercise_type": kind, "method": method, "target_min": bounds[0],
            "target_max": bounds[1], "intensity_level": level,
            "session_refs": [ref], "description": text}


def _parse_activity_exercise_text(section: str, source_name: str) -> dict[str, Any]:
    lines = _activity_source_lines(section, source_name)
    positions = [(index, header) for index, line in enumerate(lines) if (header := _day_heading(line.text, source_name, line.number))]
    if not positions:
        raise ExerciseParseError("missing_exercise_days", "No daily exercise schedule was found.", source_name=source_name)
    audit: list[dict[str, Any]] = []
    warnings: list[str] = []
    issues: list[dict[str, Any]] = []
    weekly: dict[str, Any] = {}
    targets: list[dict[str, Any]] = []
    global_lines = list(lines[:positions[0][0]])
    end = len(lines)
    for index in range(positions[-1][0] + 1, len(lines)):
        if re.match(r"^(?:[-•]\s*)?(?:cross[- ]week advice|weekly advice|daily (?:steps|movement)|progression(?: plan)?|intensity plan|recovery arrangement|sedentary(?: interruption plan| behavior reduction)?)\s*:", lines[index].text, re.I):
            end = index
            global_lines.extend(lines[index:])
            break
    all_text = "\n".join(line.text for line in global_lines)
    scale_match = re.search(r"(?:\b[01]\s*[-–]\s*10|6\s*[-–]\s*20)\s*(?:RPE\s*)?scale|(?:RPE|scale)[^\n.]{0,30}(?:\b[01]\s*[-–]\s*10|6\s*[-–]\s*20)", all_text, re.I)
    scale = scale_match[0] if scale_match else ""
    detail_start = next((i for i, line in enumerate(lines) if re.match(r"^detailed\b.*\b(?:workouts?|exercises?|training)\b", line.text, re.I)), end)
    daily_records: dict[str, list[dict[str, Any]]] = {}
    for position, (start, (day, title)) in enumerate(positions):
        stop = positions[position + 1][0] if position + 1 < len(positions) else end
        records = daily_records.setdefault(day, [])
        for record in _activity_records(lines[start + 1:stop], SourceLine(lines[start].number, title)):
            matches = [prior for prior in records if prior["line"].number < lines[detail_start].number and _activity_kinds(prior["name"]) == _activity_kinds(record["name"])] if start >= detail_start else []
            if len(matches) == 1 and _activity_kinds(record["name"]) and not re.search(r"\b(?:morning|afternoon|evening|night|am|pm)\b", record["name"], re.I) and not MINUTE_RE.search(record["duration"] or record["name"]):
                matches[0]["requirements"] += f"\n{record['name']}\n{record['requirements']}"
            else:
                records.append(record)
    for day, records in daily_records.items():
        sessions: list[dict[str, Any]] = []
        support: dict[str, list[dict[str, Any]]] = {"warm_up": [], "cool_down": []}
        stretching = False
        rest = False
        has_other_activity = False
        for record in records:
            issue_start = len(issues)
            parts = _activity_parts(record, issues)
            if not parts:
                rest = rest or bool(re.search(r"\brest\b", record["name"], re.I))
                continue
            formal_kinds = list(dict.fromkeys(kind for kind, _, _ in parts if kind in {"aerobic", "resistance"}))
            for kind, name, minutes in parts:
                requirements = record["requirements"]
                action = {"name": name, "instructions": requirements or None, "duration_minutes": minutes,
                          "sets": None, "repetitions": None, "hold_seconds": None, "rest_seconds": None,
                          "safety_tags": _safety_tags(f"{name} {requirements}")}
                if kind in {"warm_up", "stretching", "cool_down"}:
                    support["warm_up" if kind == "warm_up" else "cool_down"].append(action)
                    stretching = stretching or kind == "stretching"
                    continue
                session_kind = kind if kind in EXERCISE_SESSION_TYPES else "recovery"
                has_other_activity = has_other_activity or kind == "other"
                supervision_text = f"{name} {requirements}"
                supervised = bool(re.search(r"\b(?:under (?:medical|professional) supervision|medically supervised|supervision:\s*supervised)\b", supervision_text, re.I))
                session = {"type": session_kind, "duration_minutes": minutes,
                           "supervision": "supervised" if supervised else "unspecified",
                           "warm_up": [], "main": [action], "cool_down": [],
                           "stretching_included": "stretch" in name.lower()}
                sessions.append(session)
                ref = f"{day}:{len(sessions)}"
                local_text = _activity_intensity_text(requirements, kind, formal_kinds)
                if len(formal_kinds) <= 1:
                    local_text = f"{name}. {local_text}"
                target = _activity_target(session_kind, ref, local_text, scale)
                if target:
                    targets.append(target)
                if kind in {"aerobic", "resistance"} and minutes is None:
                    item = "exercise.aerobic_minutes_per_week" if kind == "aerobic" else "exercise.session_duration_minutes"
                    _evidence_issue(issues, "missing_activity_duration", f"State the minutes for {name}, including its own prescribed rests.", record["line"], [item])
                if kind == "aerobic" and (target is None or target["intensity_level"] == "unspecified"):
                    _evidence_issue(issues, "unclear_aerobic_intensity", f"State the intensity for {name}; include the scale if using RPE.", record["line"], ["exercise.aerobic_minutes_per_week"])
                    issues[-1]["session_ref"] = ref
                _audit(audit, f"weekly_exercise.weekly_plan.{day}.sessions[{len(sessions)-1}]", session, SourceLine(record["line"].number, f"{record['name']} | {record['duration']} | {requirements}"), "activity-specific duration and intensity")
            for issue in issues[issue_start:]:
                issue["day"] = day
        for line in global_lines:
            if re.search(r"\b(?:each|every|all)\s+(?:exercise\s+|training\s+)?sessions?\b", line.text, re.I):
                for kind in ("warm_up", "stretching", "cool_down"):
                    if ACTIVITY_KIND_PATTERNS[kind].search(line.text):
                        support["warm_up" if kind == "warm_up" else "cool_down"].append({"name": line.text, "instructions": None, "duration_minutes": None, "safety_tags": _safety_tags(line.text)})
                        stretching = stretching or kind == "stretching"
        if sessions:
            # Count shared warm-ups and cool-downs once.
            host = next((session for session in sessions if session["type"] in {"aerobic", "resistance"}), sessions[0])
            host["warm_up"].extend(support["warm_up"])
            host["cool_down"].extend(support["cool_down"])
            host["stretching_included"] = host["stretching_included"] or stretching
        elif support["warm_up"] or support["cool_down"]:
            sessions.append({"type": "recovery", "duration_minutes": None, "supervision": "unspecified", "warm_up": support["warm_up"], "main": [], "cool_down": support["cool_down"], "stretching_included": stretching})
        day_type = "training" if has_other_activity or any(session["type"] in {"aerobic", "resistance"} for session in sessions) else "rest" if rest and not sessions else "recovery" if sessions else "unplanned"
        weekly[day] = {"day_type": day_type, "sessions": sessions}
    for day in EXERCISE_PLAN_DAYS:
        if day not in weekly:
            _evidence_issue(issues, "missing_exercise_day", f"State the activities or rest arrangement for {day}.", SourceLine(0, day), ["exercise.aerobic_minutes_per_week", "exercise.resistance_training_sessions_per_week", "exercise.recovery_days_per_week"])
            weekly[day] = {"day_type": "unplanned", "sessions": []}
    steps = _parse_daily_steps(lines, source_name=source_name, audit=audit, warnings=warnings)
    step_target = next((line for line in lines if re.search(r"\bsteps?\s*(?:/\s*day|per\s+day|daily)\b|\b(?:daily|per.day)\b[^.\n]*\bsteps\b", line.text, re.I)), None)
    if steps["target_steps_per_day"] is None and step_target:
        _evidence_issue(issues, "unclear_daily_step_target", "Clarify the stated daily step target.", step_target, ["exercise.daily_step_plan"])
    progression_lines = [line for line in lines if PROGRESSION_ADVICE_RE.search(line.text)]
    sedentary_lines = [line for line in lines if SEDENTARY_ADVICE_RE.search(line.text)]
    recovery_lines = [line for line in global_lines if re.search(r"\b(?:rest|recovery)\b", line.text, re.I)]
    # Activity-specific intensity takes precedence.
    targeted_refs = {ref for target in targets for ref in target["session_refs"]}
    for line in global_lines:
        kinds = [kind for kind in _activity_kinds(line.text) if kind in {"aerobic", "resistance"}]
        if len(kinds) != 1 or PROGRESSION_ADVICE_RE.search(line.text):
            continue
        for ref in _session_refs(weekly, kinds[0]):
            if ref not in targeted_refs:
                target = _activity_target(kinds[0], ref, line.text, scale)
                if target:
                    targets.append(target)
    resolved_aerobic = {ref for target in targets if target["intensity_level"] != "unspecified" for ref in target["session_refs"]}
    issues = [issue for issue in issues if not (issue["code"] == "unclear_aerobic_intensity" and issue.get("session_ref") in resolved_aerobic)]
    weekly_exercise = {"daily_steps": steps, "weekly_plan": weekly,
                       "intensity_plan": {"targets": targets},
                       "progression_plan": _parse_progression_plan(progression_lines, source_name, audit),
                       "recovery_plan": _parse_recovery_plan(recovery_lines),
                       "sedentary_plan": _parse_sedentary_plan(sedentary_lines, source_name, audit)}
    safety_errors = [exercise_safety_validation_error(issue["code"], "weekly_exercise.weekly_plan", issue["source_text"], [key for key in issue["affected_score_item_ids"] if key.startswith("redline.")], issue["message"]) for issue in issues if any(key.startswith("redline.") for key in issue["affected_score_item_ids"])]
    return {"weekly_exercise": weekly_exercise, "audit": audit, "warnings": warnings,
            "evidence_issues": issues, "validation_errors": safety_errors}


def _exercise_item_evidence(
    exercise_score: dict[str, Any], issues: list[dict[str, Any]], audit: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    fields = {
        "exercise.daily_step_plan": "daily_steps",
        "exercise.progressive_overload_principle": "progression_plan",
        "exercise.intensity_quantification_method": "intensity_plan",
        "exercise.sedentary_behavior_reduction": "sedentary_plan",
    }
    activity_types = {
        "exercise.aerobic_minutes_per_week": "aerobic",
        "exercise.resistance_training_sessions_per_week": "resistance",
        "exercise.session_duration_minutes": "resistance",
    }
    evidence: dict[str, dict[str, Any]] = {}
    for section in exercise_score["sections"]:
        for item in section["items"]:
            related = [issue for issue in issues if item["id"] in issue["affected_score_item_ids"]]
            status = "unclear" if related else "met" if item["score"] >= item["max_score"] else "unmet"
            source_lines = [issue["source_text"] for issue in related]
            activity_type = activity_types.get(item["id"])
            if activity_type:
                source_lines.extend(
                    entry["source_text"] for entry in audit
                    if entry["field_path"].startswith("weekly_exercise.weekly_plan.")
                    and entry["value"]["type"] == activity_type
                )
            else:
                field = fields.get(item["id"], "weekly_plan")
                source_lines.extend(entry["source_text"] for entry in audit if f"weekly_exercise.{field}" in entry["field_path"])
            reason = " ".join(dict.fromkeys(issue["message"] for issue in related))
            if not reason:
                reason = (
                    "The available prescription meets the applicable scoring requirement." if status == "met"
                    else "The required information is not stated in the plan." if item.get("value") is None
                    else "The stated prescription does not meet the applicable scoring requirement."
                )
            evidence[item["id"]] = {
                "status": status, "reason": reason,
                "source_text": "\n".join(source_lines),
            }
    return evidence


def score_exercise_text(
    text: str,
    population_rule_key: str,
    source_name: str = "<memory>",
    *,
    rules: dict[str, Any],
) -> dict[str, Any]:
    allowed_profiles = {
        str(item.get("id")) for item in rules.get("population_profiles", [])
    }
    if population_rule_key not in allowed_profiles:
        raise ValueError(
            f"population_rule_key must be one of: {', '.join(sorted(allowed_profiles))}"
        )

    section = exercise_section_text(text)
    parsed = _parse_activity_exercise_text(section, source_name)
    weekly_exercise = parsed["weekly_exercise"]
    validation_errors: list[dict[str, Any]] = []
    sessions = _exercise_sessions(weekly_exercise, validation_errors)
    if validation_errors:
        weekly_exercise["_validation_errors"] = validation_errors.copy()
    validation_errors.extend(parsed["validation_errors"])
    durations = {ref: session["duration_minutes"] for ref, session in sessions.items()}
    metric_warnings: list[str] = []
    metrics = exercise_scoring_metrics(weekly_exercise, sessions, durations, metric_warnings)
    metrics[HYPOGLYCEMIA_PREVENTION_METRIC_KEY] = _includes_complete_hypoglycemia_prevention(section)
    metrics["population_rule_key"] = population_rule_key
    issues = parsed["evidence_issues"]
    for error in validation_errors:
        _evidence_issue(issues, error["code"], error["message"], SourceLine(0, str(error.get("raw_value", ""))), error["affected_score_item_ids"])
    for day, plan in weekly_exercise["weekly_plan"].items():
        for index, session in enumerate(plan["sessions"], 1):
            ref = f"{day}:{index}"
            if session["type"] not in {"aerobic", "resistance"} or durations[ref] is not None:
                continue
            item_id = ("exercise.aerobic_minutes_per_week" if session["type"] == "aerobic"
                       else "exercise.session_duration_minutes")
            actions = "; ".join(action["name"] for action in session["main"])
            _evidence_issue(
                issues, "unknown_main_duration",
                "The main activity duration cannot be determined from the stated actions or duration breakdown.",
                SourceLine(0, f"{ref}: {actions}"), [item_id],
            )
    for warning in parsed["warnings"]:
        if warning.startswith("ignored_exercise_field: conflicting_step_targets"):
            _evidence_issue(
                issues, "unparsed_source_text", "Some source text could not be interpreted: " + warning,
                SourceLine(0, warning), ["exercise.daily_step_plan"],
            )
    scoring_metrics = {**metrics, "_validation_errors": validation_errors}
    exercise_score = score_exercise(rules, scoring_metrics)
    score_metrics = {key: metrics[key] for key in SCORE_METRIC_KEYS if key in metrics}
    evidence_gaps = [key for key in SCORE_METRIC_KEYS if key not in metrics]
    return {
        "parser_name": EXERCISE_ENGINE,
        "parser_mode": "daily_activities",
        "source_name": source_name,
        "valid": not validation_errors and not issues,
        "llm_calls": 0,
        "weekly_exercise": weekly_exercise,
        "metrics": metrics,
        "score_metrics": score_metrics,
        "scoring_evidence_gaps": evidence_gaps,
        "exercise_score": exercise_score,
        "validation_errors": validation_errors,
        "warnings": parsed["warnings"] + metric_warnings,
        "audit": parsed["audit"],
        "evidence_issues": issues,
        "item_evidence": _exercise_item_evidence(exercise_score, issues, parsed["audit"]),
    }
