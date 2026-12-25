# DeepLifestyle

DeepLifestyle generates a baseline plan and a guideline-based plan, each covering one day of meals and one week of exercise. It scores both plans and revises the guideline-based plan for quality and safety.

## Quick start

Use Python 3.10 or later. No additional packages are required.

1. Copy the [LLM configuration template](examples/llm_config.example.json) to `../ModelConfig/llm_config.json` outside the repository.
2. Set `model`, `base_url` and `protocol` for your provider. Set `api_key_env` to the name of the environment variable holding your API key.
3. Run the [example profile](examples/profile.json) from the repository root.

```sh
python main.py --input examples/profile.json --config ../ModelConfig/llm_config.json
```

The model provider receives profile data and may charge for requests. Use only data you are authorized to share.

## Inputs and results

`--input` accepts one JSON profile or an array of profiles. Optional `user_feedback` guides generation and every revision. Run `python main.py --help` for more options.

Each `Results/run-*/` directory contains plans and reports. Full runs write `base_lifestyle_score_summary.csv` and `lifestyle_score_summary.csv`. Plans that fail safety checks require manual review.
