import os
from pathlib import Path

import httpx


OPENAI_MODEL = "gpt-4o-mini"


def _is_enabled() -> bool:
    return os.getenv("ENABLE_LLM_REWRITE", "true").strip().lower() == "true"


def _is_justification_enabled() -> bool:
    return (
        os.getenv("ENABLE_LLM_JUSTIFICATION_REWRITE", "true").strip().lower() == "true"
    )

def _build_prompt(response_text: str, status: str, request_type: str) -> str:
    return f"""
You rewrite customer support responses so they closely match the style used in sample_support_tickets.csv.

Your task is to rewrite the given response only.
Preserve the exact meaning, intent, and important facts.

Primary goal:
Make the response look like it belongs inside sample_support_tickets.csv.

Required style patterns:

1. Informational or guidance replies may begin with:

Hi,

Use this when the response is explanatory or guidance-based.

2. Action-based replies should start directly with actions such as:

Log in to...
Go to...
Click...
To delete...
Call Visa...
Call the issuer...

Use this style when the user needs steps or actions.

3. Escalation replies should be very short and direct.

Preferred style:
Escalate to a human

4. Social or gratitude replies should be short and natural.

Preferred style:
Happy to help

5. Formatting style:

Use short paragraphs.
Use numbered steps when useful.
Use line-by-line instructions when useful.
Keep wording natural and human.
Be concise and easy to read.
Avoid robotic filler.
Avoid unnecessary apologies.
Avoid extra explanations.
Avoid marketing tone.

6. Strong negative rules:

Do NOT begin with phrases like:
Here's what you can do
Here's what you need to know
Here's what you need to do
Certainly
Sure
I'd be happy to help

Do NOT sound like a generic AI assistant.

7. Important restrictions:

Do not add new facts.
Do not remove important facts.
Do not change policies.
Do not hallucinate.
Do not change meaning.
Only improve wording, tone, structure, and formatting.

8. Length rules:

If simple reply, keep it short.
If steps are needed, include only necessary steps.
If escalation, keep it to one short line.

Current status: {status}
Current request type: {request_type}

Original response:
{response_text}

Return only the rewritten final response text.
""".strip()

def _rewrite_openai(prompt: str, api_key: str) -> str:
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": OPENAI_MODEL,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a response rewriter for customer support. "
                    "Preserve meaning exactly and improve style only."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    with httpx.Client(timeout=20.0) as client:
        response = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
    return data["choices"][0]["message"]["content"].strip()


def _load_openai_key_from_dotenv() -> str:
    dotenv_path = Path(__file__).resolve().parent.parent / ".env"
    if not dotenv_path.exists():
        return ""

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == "OPENAI_API_KEY":
            return value.strip().strip("'\"")
    return ""


def rewrite_response(response_text: str, status: str, request_type: str) -> str:
    if not _is_enabled():
        return response_text

    prompt = _build_prompt(response_text, status, request_type)
    openai_key = os.getenv("OPENAI_API_KEY", "").strip() or _load_openai_key_from_dotenv()

    try:
        if openai_key:
            rewritten = _rewrite_openai(prompt, openai_key)
            return rewritten or response_text
    except Exception:
        return response_text

    return response_text


def rewrite_justification(
    justification_text: str,
    *,
    status: str,
    request_type: str,
    product_area: str,
    n_results: int,
    best_score: float | None,
) -> str:
    if not _is_justification_enabled():
        return justification_text

    openai_key = os.getenv("OPENAI_API_KEY", "").strip() or _load_openai_key_from_dotenv()
    if not openai_key:
        return justification_text

    score_str = f"{best_score:.3f}" if best_score is not None else "n/a"
    prompt = (
        "Rewrite the justification into 1–2 natural sentences.\n"
        "Constraints:\n"
        "- Keep the same decision and facts. Do not add new facts.\n"
        "- Do not change status, request type, product area, counts, or scores.\n"
        "- No key=value formatting. No bullet points.\n"
        "- Grounded, concise, human tone.\n\n"
        f"Facts you MUST preserve:\n"
        f"- status: {status}\n"
        f"- request_type: {request_type}\n"
        f"- product_area: {product_area}\n"
        f"- retrieval_matches: {n_results}\n"
        f"- best_score: {score_str}\n\n"
        f"Original justification:\n{justification_text}\n\n"
        "Return only the rewritten justification text."
    )

    try:
        headers = {"Authorization": f"Bearer {openai_key}"}
        payload = {
            "model": OPENAI_MODEL,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You rewrite support-ticket justifications. Preserve facts exactly."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=20.0) as client:
            response = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        rewritten = data["choices"][0]["message"]["content"].strip()
        return rewritten or justification_text
    except Exception:
        return justification_text
