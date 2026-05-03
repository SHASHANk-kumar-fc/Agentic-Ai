import os
from collections import Counter

from openai import OpenAI

from ingestion import Chunk


MAX_CONTEXT_CHUNKS = 3
_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        _client = OpenAI(api_key=api_key)
    return _client


def _most_common_product_area(results: list[tuple[Chunk, float]]) -> str:
    if not results:
        return "general"

    areas = [chunk.product_area for chunk, _score in results if chunk.product_area]
    if not areas:
        return "general"

    return Counter(areas).most_common(1)[0][0]


def _call_llm(issue: str, context: str) -> str:
    client = _get_client()
    completion = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Write a friendly plain-text support reply using ONLY the provided "
                    "documentation, with no markdown, no URLs, and no bullet dashes. "
                    "Start the response with 'Hi,'."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Customer issue:\n{issue}\n\n"
                    f"Corpus context:\n{context}\n\n"
                    "Write a reply strictly based on the docs."
                ),
            },
        ],
    )
    return (completion.choices[0].message.content or "").strip()


def build_response(
    issue: str,
    top_results: list[tuple[Chunk, float]],
    status: str,
    request_type: str,
) -> tuple[str, str]:
    if request_type == "social":
        return "You're welcome, happy to help.", "general"

    if status == "Escalated":
        product_area = _most_common_product_area(top_results)
        if request_type == "invalid":
            return "This is not a valid request. Please provide more details.", product_area
        return "Your request has been escalated to a human support agent.", product_area

    context_results = top_results[:MAX_CONTEXT_CHUNKS]
    product_area = _most_common_product_area(context_results)
    context = "\n\n---\n\n".join(chunk.text for chunk, _score in context_results)
    response_text = _call_llm(issue, context)
    return response_text, product_area
