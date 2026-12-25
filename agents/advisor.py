"""Advisor Agent. Generate, split and revise lifestyle recommendations."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from tools import ROOT
from tools.llm import LLMRunner
from .knowledge import write_text_file

DIET_MARKER = "<!-- DOMAIN:diet -->"
EXERCISE_MARKER = "<!-- DOMAIN:exercise -->"


@cache
def prompt_template(name: str) -> dict[str, str]:
    """Load the main prompt and any named sections separated by a line starting with '--- '."""
    text = (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8-sig")
    sections = {}
    for block in ("body\n" + text).split("\n--- "):
        key, value = block.split("\n", 1)
        if key in sections or not value.strip():
            raise ValueError(f"Duplicate or empty section {key!r} in {name}.txt")
        sections[key] = value.strip()
    return sections


def validate_response_text(text: str, stage_name: str) -> None:
    if not text.strip():
        raise ValueError(f"{stage_name} response is empty.")
    if "\ufffd" in text:
        raise ValueError(f"{stage_name} response contains a Unicode replacement character.")


class LifestyleSectionError(ValueError):
    """A generated plan violates the diet/exercise boundary protocol."""


@dataclass(frozen=True)
class LifestyleSections:
    diet_text: str
    exercise_text: str


def parse_lifestyle_sections(text: str) -> LifestyleSections:
    """Split on machine markers, independent of language and section headings."""
    for marker in (DIET_MARKER, EXERCISE_MARKER):
        count = text.count(marker)
        if count != 1:
            raise LifestyleSectionError(f"expected {marker!r} exactly once, found {count}")
    if text.index(EXERCISE_MARKER) < text.index(DIET_MARKER):
        raise LifestyleSectionError("exercise marker appears before diet marker")
    if not text.startswith(DIET_MARKER):
        raise LifestyleSectionError("diet marker must be the first content in the file")

    diet, exercise = text[len(DIET_MARKER):].split(EXERCISE_MARKER)
    # Strip just one framing CRLF, CR or LF at each boundary. Preserve body indentation.
    diet = diet.removeprefix("\r").removeprefix("\n")
    diet = diet.removesuffix("\n").removesuffix("\r")
    exercise = exercise.removeprefix("\r").removeprefix("\n").rstrip()
    if not diet.strip() or not exercise:
        raise LifestyleSectionError("Diet and exercise sections must both contain text.")
    return LifestyleSections(diet, exercise)


def build_sectioned_lifestyle_text(diet_text: str, exercise_text: str) -> str:
    """Reassemble the marked protocol after single-domain revisions."""
    for marker in (DIET_MARKER, EXERCISE_MARKER):
        if marker in diet_text or marker in exercise_text:
            raise LifestyleSectionError(f"domain body contains reserved marker {marker!r}")
    return f"{DIET_MARKER}\n{diet_text}\n{EXERCISE_MARKER}\n{exercise_text}"


def merge_lifestyle_for_publication(diet_text: str, exercise_text: str) -> str:
    """Join both bodies without markers or extra headings."""
    return f"{diet_text}\n{exercise_text}"


def generate_plan(
    stage: str,
    user_id: str,
    prompt: str,
    runner: LLMRunner,
    paths: dict[str, Path],
    *,
    print_prompt: bool,
) -> dict[str, Any]:
    """Save the exact request and, for a full plan, both machine-labelled sections."""
    write_text_file(prompt, paths["prompt_dir"] / f"{stage}_prompt.txt")
    name = f"{user_id}_{stage}_prompt"
    if print_prompt:
        print(f"===== {name} =====\n{prompt}\n")
    row = {"prompt": prompt, **runner.run(prompt)}
    text = row["response_text"]
    validate_response_text(text, name)
    if stage == "base":
        # A baseline may also be free-form. Preserve its original text for scoring.
        if text.startswith(DIET_MARKER) and EXERCISE_MARKER in text:
            parse_lifestyle_sections(text)
        row["saved_base_lifestyle_file"] = str(write_text_file(text, paths["base_lifestyle_file"]))
        return row

    protocol = write_text_file(text, paths["lifestyle_candidate_protocol_file"])
    sections = parse_lifestyle_sections(text)
    diet = write_text_file(sections.diet_text, paths["lifestyle_candidate_diet_file"])
    exercise = write_text_file(sections.exercise_text, paths["lifestyle_candidate_exercise_file"])
    candidate = write_text_file(
        merge_lifestyle_for_publication(sections.diet_text, sections.exercise_text),
        paths["lifestyle_candidate_file"],
    )
    row.update(
        saved_lifestyle_protocol_file=str(protocol),
        saved_lifestyle_candidate_file=str(candidate),
        saved_diet_candidate_file=str(diet),
        saved_exercise_candidate_file=str(exercise),
    )
    return row


def request_revision(
    runner: LLMRunner, prompt: str, phase: str, domain: str, stem: str, work_dir: Path, print_prompt: bool,
) -> dict[str, Any]:
    """Request a single domain and leave acceptance decisions to the Reviewer."""
    write_text_file(prompt, work_dir / f"{stem}_prompt.txt")
    if print_prompt:
        print(f"===== {stem} =====\n{prompt}\n")
    response = runner.run(
        prompt,
        prompt_template("lifestyle")["revision_system"].format(domain=domain, phase=phase),
    )
    if isinstance(response, dict) and isinstance(response.get("response_text"), str):
        write_text_file(response["response_text"], work_dir / f"{stem}_response.txt")
    return response
