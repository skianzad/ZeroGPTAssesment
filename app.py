# app.py
import asyncio
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import AsyncOpenAI
from quart import Quart, jsonify, request

load_dotenv()

app = Quart(__name__)

MODEL = os.getenv("OPENAI_MODEL", "gpt-5-nano")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.getenv("OPENAI_API_KEY")

CATEGORIES = ["overall", "cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

# Prompt tuned to satisfy your Response Schema (scores + feedback + confidence is computed server-side)
PROMPT_TEMPLATE = """Please grade the essay using the rubric.

Rubric:
{rubric}

{user_preference_block}

{graded_examples_block}

Output requirements (must follow exactly):
- Output ONLY a single JSON object (no markdown, no code fences, no extra words).
- Include ALL keys exactly:
  overall, cohesion, syntax, vocabulary, phraseology, grammar, conventions, feedback
- Each score value MUST be a number between 1 and 5 (not a string).
- feedback MUST be an object with:
  strengths: array of strings (1 to 5 items)
  improvements: array of strings (1 to 5 items)
- Do not include null, NaN, or extra keys.

Return JSON in this exact shape:
{{
  "overall": 0,
  "cohesion": 0,
  "syntax": 0,
  "vocabulary": 0,
  "phraseology": 0,
  "grammar": 0,
  "conventions": 0,
  "feedback": {{
    "strengths": [""],
    "improvements": [""]
  }}
}}

Essay:
{essay}
"""

# ---------------------------
# Validation helpers
# ---------------------------

def _err(msg: str, status: int = 400):
    return jsonify({"error": msg}), status

def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def _strip_code_fences(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))

def _validate_request(payload: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Tuple[Any, int]]]:
    # required
    essay = payload.get("essay")
    rubric = payload.get("rubric")

    if not isinstance(essay, str):
        return None, (_err("Field 'essay' must be a string"), 400)[0]
    if not isinstance(rubric, str):
        return None, (_err("Field 'rubric' must be a string"), 400)[0]

    if len(essay) < 10 or len(essay) > 10000:
        return None, (_err("Field 'essay' length must be between 10 and 10000"), 400)[0]
    if len(rubric) < 50 or len(rubric) > 5000:
        return None, (_err("Field 'rubric' length must be between 50 and 5000"), 400)[0]

    graded_examples = payload.get("graded_examples")
    if graded_examples is not None:
        if not isinstance(graded_examples, list):
            return None, (_err("Field 'graded_examples' must be an array if provided"), 400)[0]
        if len(graded_examples) > 10:
            return None, (_err("Field 'graded_examples' maxItems is 10"), 400)[0]

        # validate each example minimally
        for i, ex in enumerate(graded_examples):
            if not isinstance(ex, dict):
                return None, (_err(f"graded_examples[{i}] must be an object"), 400)[0]
            if "essay" in ex and not isinstance(ex["essay"], str):
                return None, (_err(f"graded_examples[{i}].essay must be a string"), 400)[0]
            if "scores" in ex:
                if not isinstance(ex["scores"], dict):
                    return None, (_err(f"graded_examples[{i}].scores must be an object"), 400)[0]
                for k in CATEGORIES:
                    if k in ex["scores"]:
                        v = ex["scores"][k]
                        if not _is_number(v) or not (1 <= float(v) <= 5):
                            return None, (_err(f"graded_examples[{i}].scores.{k} must be a number in [1,5]"), 400)[0]

    user_pref = payload.get("user_preference_instruction")
    if user_pref is not None:
        if not isinstance(user_pref, str):
            return None, (_err("Field 'user_preference_instruction' must be a string if provided"), 400)[0]
        if len(user_pref) > 1000:
            return None, (_err("Field 'user_preference_instruction' maxLength is 1000"), 400)[0]

    return {
        "essay": essay,
        "rubric": rubric,
        "graded_examples": graded_examples,
        "user_preference_instruction": user_pref,
    }, None

def _format_user_preference(user_pref: Optional[str]) -> str:
    if not user_pref:
        return ""
    return (
        "User preference instruction (takes precedence over the rubric if there is any conflict):\n"
        + user_pref.strip()
    )

def _format_graded_examples(graded_examples: Optional[List[Dict[str, Any]]]) -> str:
    if not graded_examples:
        return ""

    lines: List[str] = ["Graded examples (use as calibration references):"]
    for i, ex in enumerate(graded_examples, start=1):
        essay = (ex.get("essay") or "") if isinstance(ex, dict) else ""
        scores = ex.get("scores") if isinstance(ex, dict) else None

        lines.append(f"Example {i}:")
        lines.append("Essay:")
        lines.append(essay[:4000])

        if isinstance(scores, dict):
            # Keep only known categories to reduce noise
            slim_scores = {k: scores[k] for k in CATEGORIES if k in scores}
            lines.append("Scores (JSON):")
            lines.append(json.dumps(slim_scores, ensure_ascii=False))
        lines.append("")
    return "\n".join(lines).strip()

def _validate_model_response(obj: Dict[str, Any]) -> Dict[str, Any]:
    # Must contain score keys and feedback
    for k in CATEGORIES:
        if k not in obj:
            raise ValueError(f"Missing key: {k}")
        if not _is_number(obj[k]):
            raise ValueError(f"Non-numeric score for {k}")
        v = float(obj[k])
        if not (1 <= v <= 5):
            raise ValueError(f"Out-of-range score for {k}: {v}")

    if "feedback" not in obj or not isinstance(obj["feedback"], dict):
        raise ValueError("Missing or invalid key: feedback")

    fb = obj["feedback"]
    strengths = fb.get("strengths")
    improvements = fb.get("improvements")

    if not isinstance(strengths, list) or not all(isinstance(x, str) for x in strengths) or not (1 <= len(strengths) <= 5):
        raise ValueError("feedback.strengths must be an array of 1 to 5 strings")
    if not isinstance(improvements, list) or not all(isinstance(x, str) for x in improvements) or not (1 <= len(improvements) <= 5):
        raise ValueError("feedback.improvements must be an array of 1 to 5 strings")

    # Normalize response to your schema fields (without processing_time/confidence yet)
    out: Dict[str, Any] = {k: float(obj[k]) for k in CATEGORIES}
    out["feedback"] = {"strengths": strengths, "improvements": improvements}
    return out

# ---------------------------
# LLM call with one retry
# ---------------------------

async def _call_grader(prompt: str) -> str:
    completion = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return (completion.choices[0].message.content or "").strip()

async def _grade_with_retry(prompt: str) -> Tuple[Dict[str, Any], float]:
    """
    Returns (validated_response, confidence)
    confidence is computed server-side:
      - 1.0 if valid on first try
      - 0.7 if needs retry but succeeds
    """
    raw1 = await _call_grader(prompt)
    txt1 = _strip_code_fences(raw1)
    try:
        obj1 = json.loads(txt1)
        validated = _validate_model_response(obj1)
        return validated, 1.0
    except Exception as e1:
        # retry with a corrective prompt
        fix_prompt = (
            "You returned invalid output previously.\n\n"
            f"Error: {str(e1)}\n\n"
            "Return ONLY a single valid JSON object with keys:\n"
            "overall, cohesion, syntax, vocabulary, phraseology, grammar, conventions, feedback\n"
            "Scores must be numbers between 1 and 5.\n"
            "feedback must be {\"strengths\": [\"...\"], \"improvements\": [\"...\"]} with 1 to 5 strings each.\n\n"
            "Now answer again.\n\n"
            + prompt
        )

        raw2 = await _call_grader(fix_prompt)
        txt2 = _strip_code_fences(raw2)
        obj2 = json.loads(txt2)
        validated = _validate_model_response(obj2)
        return validated, 0.7

# ---------------------------
# Routes
# ---------------------------

@app.get("/health")
async def health():
    return jsonify({"status": "ok"})

@app.post("/grade")
async def grade():
    if not API_KEY:
        return _err("OPENAI_API_KEY is not set", 500)

    payload = await request.get_json(force=True, silent=True)
    if not isinstance(payload, dict):
        return _err("Request body must be a JSON object", 400)

    validated_req, err_resp = _validate_request(payload)
    if err_resp is not None:
        return err_resp

    assert validated_req is not None
    essay = validated_req["essay"]
    rubric = validated_req["rubric"]
    graded_examples = validated_req["graded_examples"]
    user_pref = validated_req["user_preference_instruction"]

    user_preference_block = _format_user_preference(user_pref)
    graded_examples_block = _format_graded_examples(graded_examples)

    prompt = PROMPT_TEMPLATE.format(
        rubric=rubric,
        essay=essay,
        user_preference_block=user_preference_block,
        graded_examples_block=graded_examples_block,
    )

    start = time.perf_counter()
    try:
        scored_obj, confidence = await _grade_with_retry(prompt)
    except json.JSONDecodeError:
        return jsonify({"error": "Model returned non-JSON output"}), 502
    except Exception as e:
        return jsonify({"error": "Grading failed", "details": str(e)}), 502
    end = time.perf_counter()

    response = dict(scored_obj)
    response["processing_time"] = float(end - start)
    response["confidence"] = float(_clamp(confidence, 0.0, 1.0))
    return jsonify(response)

if __name__ == "__main__":
    # For dev only. Prefer hypercorn in real runs.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
