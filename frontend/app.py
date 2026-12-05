"""Chainlit conversational frontend entrypoint for Aarogya-RAG."""

from __future__ import annotations

import chainlit as cl

from frontend.components.chat_settings import resolve_language_code, send_language_settings
from frontend.components.response_renderer import render_response
from frontend.components.safety_alerts import format_error_notice
from frontend.components.starters import get_starters
from frontend.config import get_frontend_settings
from frontend.schemas import LanguagePreference
from frontend.services.api_client import (
    AarogyaAPIClient,
    BackendHTTPError,
    BackendTimeoutError,
    BackendUnavailableError,
    MalformedResponseError,
)


@cl.set_starters
async def set_starters() -> list[cl.Starter]:
    """Provide starter healthcare questions on the welcome screen."""
    return get_starters()


@cl.on_chat_start
async def on_chat_start() -> None:
    """Initialize session state, API client, and language selector."""
    settings = get_frontend_settings()
    client = AarogyaAPIClient(
        base_url=settings.BACKEND_API_URL,
        timeout_seconds=settings.API_TIMEOUT_SECONDS,
    )
    cl.user_session.set("api_client", client)
    cl.user_session.set("language", "auto")
    cl.user_session.set("in_flight", False)
    await send_language_settings()


@cl.on_settings_update
async def on_settings_update(settings_dict: dict) -> None:
    """Persist selected response language in the temporary Chainlit user session."""
    lang_code = resolve_language_code(settings_dict)
    cl.user_session.set("language", lang_code)


@cl.on_message
async def on_message(message: cl.Message) -> None:
    """Forward user query to FastAPI and render the verified response."""
    if cl.user_session.get("in_flight", False):
        await cl.Message(
            content=format_error_notice(
                "Request Already in Progress",
                "Please wait for the current healthcare query to finish before sending another.",
            )
        ).send()
        return

    query_text = (message.content or "").strip()
    if not query_text:
        await cl.Message(
            content=format_error_notice(
                "Empty Question",
                "Please enter a healthcare question in English, Hindi, or Hinglish.",
            )
        ).send()
        return

    client: AarogyaAPIClient | None = cl.user_session.get("api_client")
    if client is None:
        settings = get_frontend_settings()
        client = AarogyaAPIClient(
            base_url=settings.BACKEND_API_URL,
            timeout_seconds=settings.API_TIMEOUT_SECONDS,
        )
        cl.user_session.set("api_client", client)

    lang: LanguagePreference = cl.user_session.get("language", "auto")
    cl.user_session.set("in_flight", True)

    loading_msg = cl.Message(content="Processing healthcare query...")
    await loading_msg.send()

    try:
        response_payload = await client.query(query_text, language=lang)
        rendered = render_response(response_payload)
        loading_msg.content = rendered.markdown
        await loading_msg.update()
    except BackendTimeoutError:
        loading_msg.content = format_error_notice(
            "Request Timed Out",
            "The backend took too long to respond. Please try again in a moment.",
        )
        await loading_msg.update()
    except BackendUnavailableError:
        loading_msg.content = format_error_notice(
            "Backend Unavailable",
            "Unable to reach the Aarogya-RAG backend service. Ensure FastAPI is running.",
        )
        await loading_msg.update()
    except BackendHTTPError as exc:
        loading_msg.content = format_error_notice(
            f"Service Error (HTTP {exc.status_code})",
            "The backend could not process this request. Please review your input and retry.",
        )
        await loading_msg.update()
    except MalformedResponseError:
        loading_msg.content = format_error_notice(
            "Invalid Response",
            "Received an unexpected response format from the backend.",
        )
        await loading_msg.update()
    finally:
        cl.user_session.set("in_flight", False)


@cl.on_chat_end
async def on_chat_end() -> None:
    """Clean up HTTPX client resources when the session ends."""
    client: AarogyaAPIClient | None = cl.user_session.get("api_client")
    if client is not None:
        await client.aclose()
