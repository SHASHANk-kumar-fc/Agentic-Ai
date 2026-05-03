import re


REPLY_THRESHOLD = 0.02
ESCALATE_THRESHOLD = 0.015
SOCIAL_MAX_WORDS = 8
INVALID_MAX_WORDS = 5

BUG_KEYWORDS = [
    "bug",
    "crash",
    "broken",
    "exception",
    "traceback",
    "not working",
    "fails",
    "failure",
    "500",
    "timeout",
    "freeze",
    "down",
    "outage",
]

FEATURE_KEYWORDS = [
    "feature",
    "add",
    "wish",
    "would like",
    "enhancement",
    "suggestion",
    "improve",
    "can you add",
    "please add",
]

SOCIAL_KEYWORDS = [
    "thank you",
    "thanks",
    "thank u",
    "thx",
    "cheers",
    "appreciate",
    "great",
    "awesome",
    "perfect",
    "wonderful",
]

INVALID_KEYWORDS = [
    "hello",
    "hi",
    "test",
    "abc",
    "nothing",
    "random",
]


def keyword_match(text: str, keywords: list[str]) -> bool:
    normalized = text.lower()
    for keyword in keywords:
        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
        if re.search(pattern, normalized):
            return True
    return False


def classify_request_type(issue: str, subject: str) -> str:
    combined = f"{issue} {subject}".strip().lower()
    word_count = len(combined.split())

    if keyword_match(combined, SOCIAL_KEYWORDS) and word_count <= SOCIAL_MAX_WORDS:
        return "social"

    if keyword_match(combined, INVALID_KEYWORDS) and word_count <= INVALID_MAX_WORDS:
        return "invalid"

    if keyword_match(combined, BUG_KEYWORDS):
        return "bug"

    if keyword_match(combined, FEATURE_KEYWORDS):
        return "feature_request"

    return "product_issue"


def decide_status(
    request_type: str, top_results: list[tuple[object, float]], company_known: bool
) -> tuple[str, str]:
    if request_type == "social":
        return "Replied", "Social acknowledgement can be handled automatically."

    if request_type == "invalid":
        return "Replied", "Message is too short or unclear and needs more details."

    if not company_known:
        return "Escalated", "Company knowledge base is unavailable."

    if not top_results:
        return "Escalated", "No relevant support context was found."

    best_score = float(top_results[0][1])
    if best_score < ESCALATE_THRESHOLD:
        return "Escalated", "Retrieved context confidence is too low."

    if request_type == "bug" and best_score < REPLY_THRESHOLD:
        return "Escalated", "Bug reports require higher confidence to auto-reply."

    return "Replied", "Relevant support documentation was retrieved with sufficient confidence."
