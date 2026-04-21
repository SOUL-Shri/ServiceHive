"""
intent.py
Lightweight, deterministic intent pre-classifier.

This runs *before* the LLM to provide a fast initial signal.
The LangGraph node can override based on richer LLM reasoning.
"""

import re
from enum import Enum


class Intent(str, Enum):
    GREETING = "greeting"
    PRODUCT_INQUIRY = "product_inquiry"
    HIGH_INTENT = "high_intent"
    UNKNOWN = "unknown"


# --------------------------------------------------------------------------- #
# Keyword banks
# --------------------------------------------------------------------------- #

_GREETING_PATTERNS = re.compile(
    r"\b(hi|hello|hey|howdy|good\s+(morning|afternoon|evening)|greetings|what'?s up)\b",
    re.IGNORECASE,
)

_PRODUCT_PATTERNS = re.compile(
    r"\b(price|pricing|plan|cost|feature|resolution|caption|storage|refund|cancel|"
    r"support|subscription|basic|pro|include|offer|tell me about|what is|how much)\b",
    re.IGNORECASE,
)

_HIGH_INTENT_PATTERNS = re.compile(
    r"\b(sign.?up|subscribe|buy|purchase|get started|try|i want|i'?d like|"
    r"ready|sounds good|let'?s go|sign me up|start my|upgrade|join)\b",
    re.IGNORECASE,
)


def classify_intent(text: str) -> Intent:
    """Return a rough intent label based on keyword matching."""
    if _HIGH_INTENT_PATTERNS.search(text):
        return Intent.HIGH_INTENT
    if _PRODUCT_PATTERNS.search(text):
        return Intent.PRODUCT_INQUIRY
    if _GREETING_PATTERNS.search(text):
        return Intent.GREETING
    return Intent.UNKNOWN
