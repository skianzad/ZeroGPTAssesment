import json
import os

from openai import OpenAI
from openai import AsyncOpenAI

from dotenv import load_dotenv
load_dotenv()


PROMPT = """You are a strict JSON generator.

Task: Parse the rubric markdown into a JSON array of criteria.

Output rules:
- Output ONLY valid JSON (no markdown, no code fences, no extra text).
- Use double quotes for all strings.
- Ensure the output matches the schema exactly.
- Include all criteria found in the rubric.



Return JSON in this exact shape:
[
  {{
    "id": 0,
    "group": "",
    "name": "",
    "value_opts": {{
      "score": "",
      "score_comment": "",
      "description": ""
    }}
  }}
]

Group mapping rules:
- Criteria 1–15 → "content_ideas"
- Criteria 16–25 → "organization_structure"
- Criteria 26–35 → "language_style"
- Criteria 36–43 → "mechanics"
- Criteria 44–50 → "research_documentation"

Rubric:
{rubric}
"""


def load_rubric():
    with open("data/long_rubric_for_parsing.md", "r") as f:
        return f.read()


def save_parsed_rubric(parsed_rubric):
    with open("results/parsed_rubric.json", "w") as f:
        json.dump(parsed_rubric, f)


client = OpenAI(
    base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENAI_API_KEY")
)

rubric = load_rubric()

completion = client.chat.completions.create(
    model="gpt-5-nano",
    messages=[{"role": "user", "content": PROMPT.format(rubric=rubric)}],
    temperature=0,

)

parsed_rubric = json.loads(completion.choices[0].message.content)
save_parsed_rubric(parsed_rubric)
