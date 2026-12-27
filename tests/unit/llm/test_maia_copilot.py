"""MaIA companion: personas, the no-forecast rule, honest silence without a provider, session memory."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from src.infrastructure.llm.copilot_engine import MaIACopilotEngine, UNAVAILABLE_TEXT
from src.infrastructure.llm.persona_prompts import (
    LEGAL_DISCLAIMER_RU,
    OLED_EXPRESSIONS,
    PERSONA_METADATA,
    PersonaType,
    build_system_prompt,
)


@pytest.fixture
def engine(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return MaIACopilotEngine()


@pytest.mark.parametrize("persona", list(PersonaType))
def test_every_persona_is_complete_and_forbids_forecasts(persona):
    assert {"name", "badge", "description", "sample_greeting"} <= PERSONA_METADATA[persona].keys()
    assert {"neutral", "analytical"} <= OLED_EXPRESSIONS[persona].keys()
    prompt = build_system_prompt(persona, user_deposit=1234.0).lower()
    assert "не прогнозируй" in prompt or "не давай прогноз" in prompt or "прогнозов" in prompt
    assert "1234" in prompt.replace(",", "").replace(" ", "")


def test_without_a_provider_maia_says_so_instead_of_inventing(engine):
    response = asyncio.run(engine.generate_response("Куда пойдёт BTC?"))
    assert response.text == UNAVAILABLE_TEXT
    assert response.provider_used is None
    assert engine._get_history("default_user") == []


def test_answer_carries_the_disclaimer_and_is_remembered(engine):
    engine._call_groq = AsyncMock(return_value="<think>черновик</think>Сначала поставь стоп.")

    async def talk():
        first = await engine.generate_response("Хочу лонг", persona=PersonaType.ZEN, session_id="s")
        await engine.generate_response("А стоп?", persona=PersonaType.ZEN, session_id="s")
        return first

    first = asyncio.run(talk())
    assert first.text == f"Сначала поставь стоп.\n\n{LEGAL_DISCLAIMER_RU}"
    assert (first.persona, first.provider_used) == (PersonaType.ZEN, "groq")
    assert [m.role for m in engine._get_history("s")] == ["user", "assistant"] * 2


def test_next_provider_is_tried_when_the_first_is_silent(engine):
    engine._call_groq = AsyncMock(return_value=None)
    engine._call_gemini = AsyncMock(return_value="Ответ")
    assert asyncio.run(engine.generate_response("?")).provider_used == "gemini"
