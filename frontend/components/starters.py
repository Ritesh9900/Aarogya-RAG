"""Chainlit Starters for English, Hindi, and Hinglish sample healthcare queries."""

from __future__ import annotations

import chainlit as cl


def get_starters() -> list[cl.Starter]:
    """Return suggested starter questions across supported diseases and languages."""
    return [
        cl.Starter(
            label="Diabetes symptoms (English)",
            message="What are the common symptoms of type 2 diabetes?",
        ),
        cl.Starter(
            label="Hypertension prevention (English)",
            message="How can hypertension be prevented?",
        ),
        cl.Starter(
            label="डेंगू के लक्षण (Hindi)",
            message="डेंगू के लक्षण क्या हैं?",
        ),
        cl.Starter(
            label="Asthma triggers (Hinglish)",
            message="Asthma ke common triggers kya hain?",
        ),
    ]
