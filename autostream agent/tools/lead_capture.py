"""
lead_capture.py
Mock lead capture tool called only when all required fields are collected.
"""

import datetime
import json
from pathlib import Path


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Simulates a CRM API call to capture a qualified lead.

    Args:
        name:     Full name of the prospect.
        email:    Contact email address.
        platform: Creator platform (e.g. YouTube, Instagram, TikTok).

    Returns:
        A confirmation dict mimicking a backend response.
    """
    lead = {
        "status": "success",
        "lead_id": f"AS-{abs(hash(email)) % 100000:05d}",
        "name": name,
        "email": email,
        "platform": platform,
        "captured_at": datetime.datetime.utcnow().isoformat() + "Z",
        "assigned_to": "sales@autostream.io",
    }

    # Pretty-print to console (simulates backend logging)
    print("\n" + "=" * 55)
    print("  ✅  LEAD CAPTURED SUCCESSFULLY")
    print("=" * 55)
    for key, value in lead.items():
        print(f"  {key:<15}: {value}")
    print("=" * 55 + "\n")

    # Persist to a local file so the demo run has tangible output
    output_path = Path(__file__).parent.parent / "captured_leads.jsonl"
    with open(output_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(lead) + "\n")

    return lead
