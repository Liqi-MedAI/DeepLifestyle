"""Command-line entry point for the DeepLifestyle recommendation workflow."""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from agents import advisor, knowledge, profiler, reviewer
from agents.knowledge import RESULTS_DIR, write_json_file
from tools import llm, validator
from tools.lifestyle_structure import EXERCISE_ENGINE


def cli_path(value: str) -> Path:
    """Resolve all CLI paths once against the caller's working directory."""
    return Path(value).expanduser().resolve()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate and revise with the selected LLM, structure diet and match food_id values "
            "with the default model, and score exercise deterministically with local rules."
        )
    )
    parser.add_argument("--input", type=cli_path, required=True, help="JSON file with one or more user profiles.")
    parser.add_argument("--config", "--api-info-file", type=cli_path, required=True, help="External model profiles in JSON format.")
    parser.add_argument("--provider", help="Generation and revision profile. Omit to use the default.")
    parser.add_argument("--default-provider", help="Override the default profile for dietary analysis and generation.")
    parser.add_argument("--default-model", help="Override the default profile's model ID.")
    parser.add_argument("--model", help="Override the model ID for generation and revision only.")
    parser.add_argument("--base-url", help="Override the generation profile's base address.")
    parser.add_argument("--api-key", help="Override the generation credential. Prefer the configured environment variable.")
    parser.add_argument("--output-json", type=cli_path, help="Write workflow metadata and results to this file.")
    parser.add_argument(
        "--results-root", type=cli_path, default=RESULTS_DIR,
        help="Parent directory for a new run. Defaults to Results/ beside main.py.",
    )
    parser.add_argument("--print-prompt", action="store_true", help="Print prompts while still calling the model.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base-only", action="store_true")
    mode.add_argument(
        "--generate-only",
        action="store_true",
        help="Generate only the guideline-based full plan; skip base generation, scoring and revision.",
    )

    parser.add_argument(
        "--revision-output", type=cli_path,
        help="Final lifestyle output path. Defaults to <run>/<user>/{provider}_lifestyle.txt.",
    )
    parser.add_argument(
        "--revision-plan-output", type=cli_path,
        help="Revision plan JSON path. Defaults to <run>/<user>/{provider}_lifestyle_plan.json.",
    )
    parser.add_argument(
        "--revision-validation-output", type=cli_path,
        help="Final score JSON path. Defaults to <run>/<user>/score/{provider}_lifestyle_score.json.",
    )
    parser.add_argument(
        "--redline-guidelines-file",
        type=cli_path,
        default=knowledge.DEFAULT_REDLINE_GUIDELINES_FILE,
        metavar="REDLINE_GUIDELINES_FILE",
        help=(
            "Optional structured red-line guideline JSON file. "
            "Defaults to knowledge/guidelines/safety.json."
        ),
    )
    return parser.parse_args(argv)


def create_run_directory(args: argparse.Namespace, multi_user: bool) -> Path:
    """Keep automatic outputs together and protect explicitly named files."""
    directory = args.results_root / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    files = {}
    if args.output_json:
        files["workflow"] = args.output_json
    if not (args.base_only or args.generate_only):
        output, plan, score = args.revision_output, args.revision_plan_output, args.revision_validation_output
        if multi_user and (output or plan or score):
            raise ValueError("Multi-user input cannot use shared revision output paths.")
        if output:
            files["lifestyle"] = output
            files["structured"] = validator.structured_sidecar_path(output)
            for domain in ("diet", "exercise"):
                files[domain] = validator.domain_text_sidecar_path(output, domain)
        if plan:
            files["plan"] = plan
        if score:
            files["validation"] = score
            files["detail"] = score.with_suffix(".csv")
            files["errors"] = score.with_name(f"{score.stem}_errors.json")

    validator.require_distinct_artifact_paths(files)
    targets = set(files.values())
    for path in targets:
        if path.exists():
            raise ValueError(f"Output already exists. Choose a new file: {path}")
        if path in directory.parents or path.is_relative_to(directory) or targets.intersection(path.parents):
            raise ValueError(f"Conflicting output path: {path}")
        if any(parent.is_file() for parent in path.parents):
            raise ValueError(f"Output directory is a file: {path.parent}")
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def build_output_paths(args: argparse.Namespace, user_dir: Path, prefix: str) -> dict[str, Path]:
    score_dir = user_dir / "score"
    return {
        "user_results_dir": user_dir,
        "prompt_dir": user_dir / "prompt",
        "score_dir": score_dir,
        "base_lifestyle_file": user_dir / f"{prefix}_base_lifestyle.txt",
        "base_lifestyle_validation_file": score_dir / f"{prefix}_base_lifestyle_score.json",
        "lifestyle_candidate_file": user_dir / f"{prefix}_lifestyle_ori.txt",
        "lifestyle_candidate_protocol_file": user_dir / f"{prefix}_lifestyle_ori_protocol.txt",
        "lifestyle_candidate_diet_file": user_dir / f"{prefix}_lifestyle_ori_diet.txt",
        "lifestyle_candidate_exercise_file": user_dir / f"{prefix}_lifestyle_ori_exercise.txt",
        "lifestyle_candidate_validation_file": score_dir / f"{prefix}_lifestyle_ori_score.json",
        "lifestyle_revision_file": args.revision_output or user_dir / f"{prefix}_lifestyle.txt",
        "lifestyle_revision_plan_file": args.revision_plan_output or user_dir / f"{prefix}_lifestyle_plan.json",
        "lifestyle_revision_validation_file": args.revision_validation_output or score_dir / f"{prefix}_lifestyle_score.json",
    }


def emit_progress(message: str) -> None:
    print(f"[progress] {message}", flush=True)


def format_score_summary(summary: dict[str, Any]) -> str:
    labels = {"recipe_total_score": "recipe", "safety_score_full": "safety_full"}
    values = ", ".join(
        f"{labels.get(key, key)}={summary[key]}" for key in validator.SCORE_SUMMARY_FIELDS[1:]
    )
    return f"Final score for {summary['user_id']}: {values}"


def run_user_workflow(
    *,
    user: profiler.UserContext,
    lifestyle_prompt: str | None,
    args: argparse.Namespace,
    runner: llm.LLMRunner,
    diet_runner: llm.LLMRunner | None,
    paths: dict[str, Path],
) -> dict[str, Any]:
    user_id = user.summary["user_id"]
    results = {}
    output = {
        "user_id": user_id,
        "output_paths": {},
        "base_prompt_file": None if args.generate_only else str(paths["prompt_dir"] / "base_prompt.txt"),
        "lifestyle_prompt_file": None if args.base_only else str(paths["prompt_dir"] / "lifestyle_prompt.txt"),
        "results": results,
    }

    if not args.generate_only:
        emit_progress(f"{user_id}: preparing baseline.")
        results["base_prompt"] = advisor.generate_plan(
            "base", user_id, profiler.build_base_prompt(user.fields), runner, paths,
            print_prompt=args.print_prompt,
        )
        emit_progress(f"{user_id}: scoring baseline.")
        results["base_lifestyle_validation"], output["base_score_summary"] = reviewer.score_base(
            paths, user, diet_runner,
        )
    if lifestyle_prompt is None:
        return output

    output["output_paths"].update({key: str(path) for key, path in user.evidence.guideline_files.items()})
    emit_progress(f"{user_id}: preparing guideline-based plan.")
    results["lifestyle_prompt"] = advisor.generate_plan(
        "lifestyle", user_id, lifestyle_prompt, runner, paths,
        print_prompt=args.print_prompt,
    )
    results["lifestyle_prompt"]["artifact_role"] = "generated_plan" if args.generate_only else "revision_candidate"
    if args.generate_only:
        return output

    emit_progress(f"{user_id}: scoring and revising the plan.")
    review, scores = reviewer.review_plan(
        paths, user, runner, diet_runner, print_prompt=args.print_prompt,
    )
    results.update(review)
    if scores is None:
        emit_progress(f"{user_id}: {validator.NEEDS_MANUAL_REVIEW}.")
    else:
        for domain in ("diet", "exercise"):
            output["output_paths"][f"lifestyle_revision_{domain}_file"] = review["lifestyle_publication"][f"{domain}_file"]
        output["score_summary"] = scores
        emit_progress(format_score_summary(scores))
    emit_progress(f"{user_id}: complete.")
    return output


def build_workflow_output(
    args: argparse.Namespace,
    *,
    multi_user: bool,
    run_dir: Path,
    generator: llm.LLMRunner,
    diet_runner: llm.LLMRunner | None,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "generate_only" if args.generate_only else (
            "multi_user_workflow" if multi_user else "workflow"
        ),
        "provider": generator.provider,
        "model": generator.model,
        "base_url": generator.base,
        "structuring_llm": diet_runner.provider if diet_runner else None,
        "structuring_model": diet_runner.model if diet_runner else None,
        "structuring_base_url": diet_runner.base if diet_runner else None,
        "exercise_scoring_engine": EXERCISE_ENGINE if diet_runner else None,
        "exercise_scoring_llm_calls": 0,
        "results": {} if multi_user else None,
        "score_summary": [],
        "base_score_summary": [],
        "run_dir": str(run_dir),
        "normalized_input_file": str(run_dir / "workflow_user_input.json"),
        "route_output_file": str(run_dir / "route_output.json"),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    generator, diet_runner = llm.resolve_models(args)
    provider = generator.provider
    prefix = re.sub(r"[^A-Za-z0-9]+", "_", provider.upper()).strip("_")
    if not prefix:
        raise ValueError(f"Cannot derive a file prefix from provider: {provider!r}")
    emit_progress(f"Loading user input: {args.input}")
    evidence = knowledge.EvidenceRepository(args.redline_guidelines_file)
    users = profiler.prepare_users(profiler.load_user_input(args.input), evidence)
    if not users:
        raise ValueError("Provide at least one user profile.")
    # Resolve all user-specific guidelines before any model call, including baseline scoring.
    prompts = [
        None if args.base_only else profiler.build_lifestyle_prompt(u.fields, evidence.guidelines_for_user(u.summary))
        for u in users
    ]
    multi_user = len(users) > 1
    run_dir = create_run_directory(args, multi_user)
    emit_progress(f"Prepared {len(users)} user(s). Run directory: {run_dir}")
    output = build_workflow_output(
        args, multi_user=multi_user, run_dir=run_dir, generator=generator, diet_runner=diet_runner,
    )
    write_json_file([u.data for u in users] if multi_user else users[0].data, output["normalized_input_file"])

    route_results: list[dict[str, Any]] = []
    for user, prompt in zip(users, prompts, strict=True):
        user_id = user.data["user_id"]
        emit_progress(f"Starting {user_id}.")
        paths = build_output_paths(args, run_dir / user_id, prefix)
        user_output = run_user_workflow(
            user=user,
            lifestyle_prompt=prompt,
            args=args,
            runner=generator,
            diet_runner=diet_runner,
            paths=paths,
        )
        user_output["output_paths"].update({
            key: str(path) for key, path in paths.items()
            if not key.startswith("lifestyle_revision_") and path.exists()
        })
        route = evidence.route(user.summary, user_output["results"])
        route_results.append(route)
        if user_output.get("score_summary"):
            output["score_summary"].append(user_output["score_summary"])
        if user_output.get("base_score_summary"):
            output["base_score_summary"].append(user_output["base_score_summary"])
        if multi_user:
            user_output["route_result"] = route
            output["results"][user_id] = user_output
        else:
            output["results"] = user_output.get("results", {})
            output.update(user_output.get("output_paths", {}))
            output["base_prompt_file"] = user_output.get("base_prompt_file")
            output["lifestyle_prompt_file"] = user_output.get("lifestyle_prompt_file")

    write_json_file(route_results if multi_user else route_results[0], output["route_output_file"])
    output["route_context_payload"] = knowledge.build_route_context_payload([u.summary for u in users], route_results)

    output["published_count"] = len(output["score_summary"])
    output["base_scored_count"] = len(output["base_score_summary"])
    if output["base_scored_count"]:
        output.update({key: str(path) for key, path in knowledge.SCORING_FILES.items()})
        summaries_to_write = {"base_score_summary": "base_lifestyle_score_summary.csv"}
        if not args.base_only:
            summaries_to_write["score_summary"] = "lifestyle_score_summary.csv"
        for key, filename in summaries_to_write.items():
            path = validator.write_score_summary_csv(output[key], run_dir / filename)
            output[f"{key}_file"] = str(path)
    if args.output_json:
        emit_progress(f"Writing workflow output: {args.output_json}")
        write_json_file(output, args.output_json)
    emit_progress("Workflow complete.")


if __name__ == "__main__":
    main()
