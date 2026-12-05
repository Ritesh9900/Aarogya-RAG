"""Chainlit ChatSettings for multilingual response preference."""

from __future__ import annotations

import chainlit as cl
from chainlit.input_widget import Select

LANGUAGE_LABEL_TO_CODE = {
    "Auto (Recommended)": "auto",
    "English": "en",
    "Hindi (हिंदी)": "hi",
    "Hinglish": "hinglish",
}


async def send_language_settings() -> cl.ChatSettings:
    """Initialize and send the interactive language selector in Chainlit."""
    settings = await cl.ChatSettings(
        [
            Select(
                id="language_label",
                label="Preferred Response Language",
                values=list(LANGUAGE_LABEL_TO_CODE.keys()),
                initial_index=0,
            )
        ]
    ).send()
    return settings


def resolve_language_code(settings_dict: dict) -> str:
    """Map selected ChatSettings label to backend LanguagePreference code."""
    label = str(settings_dict.get("language_label", "Auto (Recommended)"))
    return LANGUAGE_LABEL_TO_CODE.get(label, "auto")
