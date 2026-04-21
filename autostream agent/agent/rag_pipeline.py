"""
rag_pipeline.py
Handles knowledge base loading and retrieval for AutoStream agent.
"""

import json
import os
from pathlib import Path
from typing import Optional


def _load_knowledge_base() -> dict:
    """Load the JSON knowledge base from disk."""
    kb_path = Path(__file__).parent.parent / "knowledge_base" / "data.json"
    with open(kb_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _format_plans(plans: list[dict]) -> str:
    lines = []
    for plan in plans:
        lines.append(f"### {plan['name']} – ${plan['price_monthly']}/month")
        for feature in plan["features"]:
            lines.append(f"  - {feature}")
        lines.append(f"  Best for: {plan['ideal_for']}")
        lines.append("")
    return "\n".join(lines)


def _format_policies(policies: list[dict]) -> str:
    lines = []
    for policy in policies:
        lines.append(f"**{policy['topic']}**: {policy['detail']}")
    return "\n".join(lines)


def retrieve_context(query: str) -> str:
    """
    Perform keyword-based retrieval from the knowledge base.
    Returns the most relevant sections as a formatted string.
    """
    kb = _load_knowledge_base()
    query_lower = query.lower()

    sections: list[str] = []

    pricing_keywords = {
        "price", "pricing", "cost", "plan", "basic", "pro",
        "month", "subscription", "pay", "cheap", "expensive",
        "features", "resolution", "4k", "720p", "video", "unlimited",
        "caption", "storage", "support", "include",
    }
    policy_keywords = {
        "refund", "cancel", "support", "policy", "billing",
        "24/7", "guarantee", "money", "back", "access",
    }

    query_tokens = set(query_lower.split())

    if query_tokens & pricing_keywords or any(kw in query_lower for kw in pricing_keywords):
        sections.append("## AutoStream Pricing & Plans\n" + _format_plans(kb["plans"]))

    if query_tokens & policy_keywords or any(kw in query_lower for kw in policy_keywords):
        sections.append("## Company Policies\n" + _format_policies(kb["policies"]))

    # Fallback: return everything if nothing matched
    if not sections:
        sections.append("## AutoStream Pricing & Plans\n" + _format_plans(kb["plans"]))
        sections.append("## Company Policies\n" + _format_policies(kb["policies"]))

    company = kb["company"]
    header = f"**Company**: {company['name']} – {company['tagline']}\n"
    return header + "\n\n".join(sections)
