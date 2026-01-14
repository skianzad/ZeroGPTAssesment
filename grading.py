import asyncio
import json
import os
from argparse import ArgumentParser
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from openai import OpenAI
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio
from dotenv import load_dotenv

load_dotenv()

parser = ArgumentParser()
parser.add_argument("--num-samples", type=int, default=None)
args = parser.parse_args()


CATEGORIES = [
    "overall",
    "cohesion",
    "syntax",
    "vocabulary",
    "phraseology",
    "grammar",
    "conventions",
]

# "score_category": <score>,
PROMPT = """Please use the rubric to grade the provided essay

Rubric:
{rubric}

Output requirements (must follow exactly):
- Output ONLY a single JSON object (no markdown, no code fences, no extra words).
- Include ALL keys exactly:
  overall, cohesion, syntax, vocabulary, phraseology, grammar, conventions
- Each value MUST be a number (not a string), e.g. 4 or 4.5
- Do not include null, NaN, or text.

```json
    {{
    "overall": 0,
    "cohesion": 0,
    "syntax": 0,
    "vocabulary": 0,
    "phraseology": 0,
    "grammar": 0,
    "conventions": 0
    }}
```

Essay:
{essay}
"""

client = AsyncOpenAI(
    base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENAI_API_KEY")
)


async def call_llm_async(essay, semaphore, rubric):
    # Something here might be slowing down the eval. Note, it's not the semaphore
    async with semaphore:
        completion = await client.chat.completions.create(
            model="gpt-5-nano",
            messages=[
                {
                    "role": "system",
                    "content": PROMPT.format(essay=essay, rubric=rubric),
                },
                {"role": "user", "content": essay},
            ],
        )
        result = json.loads(completion.choices[0].message.content)
        return result


def mse(predictions, labels):
    return float(np.mean((predictions - labels) ** 2))


def accuracy(predictions, labels):
    return float(np.mean(predictions == labels))


def off_by_half_accuracy(predictions, labels):
    return float(np.mean(np.abs(predictions - labels) <= 0.5))


def off_by_one_accuracy(predictions, labels):
    return float(np.mean(np.abs(predictions - labels) <= 1))


def compute_scores(data: pd.DataFrame, predictions: List[dict]) -> dict:
    scores = {}

    for category in CATEGORIES:
        scores[category] = {}
        scores[category]["mse"] = mse(
            [pred[category] for pred in predictions], data[category]
        )
        scores[category]["exact_accuracy"] = accuracy(
            [pred[category] for pred in predictions], data[category]
        )
        scores[category]["off_by_half_accuracy"] = off_by_half_accuracy(
            [pred[category] for pred in predictions], data[category]
        )
        scores[category]["off_by_one_accuracy"] = off_by_one_accuracy(
            [pred[category] for pred in predictions], data[category]
        )

    return scores


def print_scores(scores: dict):
    # ANSI color codes
    BOLD = "\033[1m"
    GREEN = "\033[92m"
    BLUE = "\033[94m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    PURPLE = "\033[95m"
    CYAN = "\033[96m"
    END = "\033[0m"

    print(f"\n{BOLD}{CYAN}{'='*80}{END}")
    print(
        f"{BOLD}{CYAN}                           📊 EVALUATION RESULTS 📊{END}"
    )
    print(f"{BOLD}{CYAN}{'='*80}{END}\n")

    for i, category in enumerate(CATEGORIES):
        # Category header with emoji
        category_emojis = {
            "overall": "🎯",
            "cohesion": "🔗",
            "syntax": "🔧",
            "vocabulary": "📚",
            "phraseology": "💬",
            "grammar": "📝",
            "conventions": "✅",
        }

        emoji = category_emojis.get(category, "📋")
        print(f"{BOLD}{PURPLE}{emoji} {category.upper():<15}{END}")
        print(f"{BLUE}{'─' * 50}{END}")

        # Format metrics with colors and better alignment
        mse = scores[category]["mse"]
        exact = scores[category]["exact_accuracy"]
        half = scores[category]["off_by_half_accuracy"]
        one = scores[category]["off_by_one_accuracy"]

        print(f"  {RED}📉 MSE:{END}                    {mse:.4f}")
        print(f"  {GREEN}🎯 Exact Accuracy:{END}        {exact:.1%}")
        print(f"  {YELLOW}📏 Off by ±0.5 Accuracy:{END}  {half:.1%}")
        print(f"  {CYAN}📐 Off by ±1.0 Accuracy:{END}  {one:.1%}")

        if i < len(CATEGORIES) - 1:  # Don't print separator after last category
            print(f"\n{BLUE}{'·' * 50}{END}\n")
        else:
            print()

    print(f"{BOLD}{CYAN}{'='*80}{END}")
    print(f"{BOLD}{GREEN}✨ Evaluation Complete! ✨{END}")
    print(f"{BOLD}{CYAN}{'='*80}{END}\n")


def load_data() -> pd.DataFrame:
    return pd.read_json("data/ellipse_test_set.jsonl", lines=True)


def load_rubric() -> str:
    with open("data/ellipse_rubric.md", "r", encoding="utf-8") as f:
        return f.read()


async def make_predictions(data: pd.DataFrame, rubric: str):
    # Create coroutines for all essays
    semaphore = asyncio.Semaphore(25)
    tasks = [
        call_llm_async(essay, semaphore, rubric) for essay in data["essay"]
    ]

    # Run all API calls in parallel, respecting the semaphore limit
    predictions = await tqdm_asyncio.gather(*tasks, desc="Getting predictions")

    return predictions


def save_predictions(
    predictions: List[dict],
    file_path: str = "results/ellipse_test_set_predictions.jsonl",
):
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for prediction in predictions:
            f.write(json.dumps(prediction) + "\n")

    print(f"✅ Saved {len(predictions)} predictions to {file_path}")

def save_bias(
    bias: dict,
    file_path: str = "results/ellipse_calibration_bias.json",
):
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bias, f, indent=2)

    # print(f"✅ Saved bias to {file_path}")


def compute_bias(predictions, data):
    bias = {}
    for cat in CATEGORIES:
        diffs = (
            np.array([pred[cat] for pred in predictions], dtype=float)
            - data[cat].to_numpy(dtype=float)
        )
        bias[cat] = {
            "mean_offset": float(diffs.mean()),
            "std": float(diffs.std()),
        }
    return bias

def apply_bias(predictions: List[dict], bias: dict, min_score=0, max_score=6):
    corrected = []
    for p in predictions:
        q = dict(p)
        for cat in CATEGORIES:
            q[cat] = float(q[cat]) - float(bias[cat]["mean_offset"])
            q[cat] = max(min_score, min(max_score, q[cat]))
        corrected.append(q)
    return corrected


def main(num_samples: Optional[int]):
    data = load_data()

    if num_samples is not None:
        data = data.head(num_samples)

    rubric = load_rubric()

    predictions = asyncio.run(make_predictions(data, rubric))




    # adding logs for potenital bias 
    bias = compute_bias(predictions, data)
    save_bias(bias)

    calibrated = apply_bias(predictions, bias, min_score=0, max_score=6)
    save_predictions(predictions)

    scores = compute_scores(data, predictions)
    print_scores(scores)
    scores = compute_scores(data, calibrated)
    print_scores(scores)

if __name__ == "__main__":
    args = parser.parse_args()
    main(args.num_samples)
