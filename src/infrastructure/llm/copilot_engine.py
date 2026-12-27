"""
MaIA chat engine. Sends the question to Groq, Gemini or OpenAI, whichever has a key and answers first.
When none of them answers it says so and never invents a reply.
"""

from __future__ import annotations

import os
import re
import logging
import asyncio
from typing import Dict, List, Optional
from dataclasses import dataclass

from src.infrastructure.llm.persona_prompts import PersonaType, LEGAL_DISCLAIMER_RU, build_system_prompt

logger = logging.getLogger("MaIACopilotEngine")

UNAVAILABLE_TEXT = (
    "MaIA сейчас недоступна: сервис ИИ не настроен или не отвечает. "
    "Расчёт риска работает и без неё: /risk вход стоп."
)


@dataclass
class ChatMessage:
    """Represents a message in the conversation history."""
    role: str  # "user" | "assistant" | "system"
    content: str


@dataclass
class MaIAResponse:
    text: str
    persona: PersonaType
    provider_used: Optional[str]  # None when no provider answered


class MaIACopilotEngine:
    """Conversation with MaIA. It has no market data, so the prompt forbids prices and forecasts."""

    def __init__(self, default_persona: PersonaType = PersonaType.QUANT):
        self.default_persona = default_persona
        self._session_histories: Dict[str, List[ChatMessage]] = {}

        # API Keys from environment
        self.groq_api_key = os.getenv("GROQ_API_KEY", "").strip()
        self.gemini_api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")).strip()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()

        self._init_clients()

    def _init_clients(self):
        """Groq is called over plain HTTP, the other two through their libraries when a key is set."""
        self._openai_client = None
        self._gemini_client = None

        # OpenAI
        if self.openai_api_key:
            try:
                from openai import AsyncOpenAI
                self._openai_client = AsyncOpenAI(
                    api_key=self.openai_api_key,
                    timeout=12.0
                )
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI client: {e}")

        # Google Gemini
        if self.gemini_api_key:
            try:
                from google import genai
                self._gemini_client = genai.Client(api_key=self.gemini_api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize Google Gemini client: {e}")

    def _get_history(self, session_id: str, max_turns: int = 6) -> List[ChatMessage]:
        """Retrieves bounded session conversation history."""
        if session_id not in self._session_histories:
            self._session_histories[session_id] = []
        return self._session_histories[session_id][-max_turns:]

    def _append_history(self, session_id: str, user_msg: str, assistant_msg: str):
        """Appends new interaction to session history."""
        if session_id not in self._session_histories:
            self._session_histories[session_id] = []
        self._session_histories[session_id].append(ChatMessage(role="user", content=user_msg))
        self._session_histories[session_id].append(ChatMessage(role="assistant", content=assistant_msg))
        if len(self._session_histories[session_id]) > 12:
            self._session_histories[session_id] = self._session_histories[session_id][-12:]

    def _strip_thinking_process(self, raw_text: str) -> str:
        """Strips chain-of-thought reasoning tokens (<think>...</think>) from output."""
        if not raw_text:
            return ""
        cleaned = re.sub(r"<think>[\s\S]*?<\/think>", "", raw_text, flags=re.IGNORECASE)
        cleaned = re.sub(r"<think>[\s\S]*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"<thought>[\s\S]*?<\/thought>", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^Thinking Process:[\s\S]*?\n\n", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^Thought:[\s\S]*?\n\n", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    async def _call_groq(self, system_prompt: str, user_query: str, history: List[ChatMessage]) -> Optional[str]:
        """Calls Groq API via direct high-performance aiohttp connection."""
        if not self.groq_api_key:
            return None
        import aiohttp
        candidate_models = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b", "llama-3.3-70b-versatile"]
        messages = [{"role": "system", "content": system_prompt}]
        for msg in history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": user_query})

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }

        try:
            async with aiohttp.ClientSession() as session:
                for model_name in candidate_models:
                    payload = {
                        "model": model_name,
                        "messages": messages,
                        "temperature": 0.75,
                        "max_tokens": 2048
                    }
                    try:
                        async with session.post(url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=12)) as resp:
                            data = await resp.json()
                            if "choices" in data and data["choices"]:
                                content = data["choices"][0]["message"]["content"]
                                if content and content.strip():
                                    return content.strip()
                            elif "error" in data:
                                logger.warning(f"Groq API model {model_name} returned error: {data['error'].get('message', '')}")
                    except Exception as e:
                        logger.warning(f"Groq aiohttp request for {model_name} failed: {e}")
                        continue
        except Exception as outer_err:
            logger.warning(f"Groq session creation failed: {outer_err}")
        return None

    async def _call_gemini(self, system_prompt: str, user_query: str, history: List[ChatMessage]) -> Optional[str]:
        """Calls Google Gemini 1.5/2.0 Flash API."""
        if not self._gemini_client:
            return None
        try:
            full_prompt = f"{system_prompt}\n\n"
            for msg in history:
                full_prompt += f"{msg.role.upper()}: {msg.content}\n"
            full_prompt += f"USER: {user_query}\nASSISTANT:"

            response = await asyncio.to_thread(
                self._gemini_client.models.generate_content,
                model="gemini-2.0-flash",
                contents=full_prompt,
            )
            if response and hasattr(response, "text") and response.text:
                return response.text.strip()
        except Exception as e:
            logger.warning(f"Gemini API call failed: {e}")
        return None

    async def _call_openai(self, system_prompt: str, user_query: str, history: List[ChatMessage]) -> Optional[str]:
        """Calls OpenAI GPT-4o-mini API."""
        if not self._openai_client:
            return None
        try:
            messages = [{"role": "system", "content": system_prompt}]
            for msg in history:
                messages.append({"role": msg.role, "content": msg.content})
            messages.append({"role": "user", "content": user_query})

            response = await self._openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.4,
                max_tokens=4096,
            )
            if response.choices and response.choices[0].message.content:
                return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"OpenAI API call failed: {e}")
        return None

    async def generate_response(
        self,
        query: str,
        persona: Optional[PersonaType] = None,
        user_deposit: Optional[float] = None,
        session_id: str = "default_user",
    ) -> MaIAResponse:
        active_persona = persona or self.default_persona
        system_prompt = build_system_prompt(active_persona, user_deposit=user_deposit)
        history = self._get_history(session_id)

        for name, call in (("groq", self._call_groq), ("gemini", self._call_gemini), ("openai", self._call_openai)):
            answer = self._strip_thinking_process(await call(system_prompt, query, history) or "")
            if answer:
                self._append_history(session_id, query, answer)
                return MaIAResponse(f"{answer}\n\n{LEGAL_DISCLAIMER_RU}", active_persona, name)
        return MaIAResponse(UNAVAILABLE_TEXT, active_persona, None)
