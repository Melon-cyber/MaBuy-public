import os

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456789:ABCDefGhIJKlmNoPQRsTUVwxyZ")

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from aiogram.types import CallbackQuery, Chat, Message, User

from scripts import launch_aiogram_bot as launcher
from src.infrastructure.llm import MaIAResponse, PersonaType

USER = User(id=777000111, is_bot=False, first_name="Trader")


def make_message(text):
    message = MagicMock(spec=Message)
    message.from_user = USER
    message.chat = Chat(id=USER.id, type="private")
    message.text = text
    message.bot = MagicMock(send_chat_action=AsyncMock())
    message.answer = AsyncMock()
    message.answer_voice = AsyncMock()
    return message


def make_button(data):
    button = MagicMock(spec=CallbackQuery)
    button.from_user = USER
    button.data = data
    button.answer = AsyncMock()
    button.message = make_message("")
    button.message.edit_text = AsyncMock()
    return button


async def route(event):
    """Finds the handler the way aiogram does: the first one whose filters all match."""
    observer = launcher.router.callback_query if isinstance(event, CallbackQuery) else launcher.router.message
    for handler in observer.handlers:
        matched, _ = await handler.check(event, bot=MagicMock(id=1))
        if matched:
            return handler.callback.__name__
    return None


class TestAiogramBot(unittest.IsolatedAsyncioTestCase):
    async def test_persona_panel_and_choice(self):
        message = make_message("/persona")
        await launcher.cmd_persona(message)
        self.assertIn("MaIA", message.answer.call_args[0][0])

        button = make_button("set_persona_zen")
        await launcher.cq_set_persona(button)
        self.assertEqual(launcher.user_persona_map[str(USER.id)], PersonaType.ZEN)
        self.assertIn("Дзен", button.message.edit_text.call_args[0][0])

    async def test_ask_without_a_question_shows_help(self):
        message = make_message("/ask")
        await launcher.cmd_ask(message)
        self.assertIn("прогнозов и сигналов не даёт", message.answer.call_args[0][0])

    async def test_unavailable_maia_does_not_spend_the_daily_limit(self):
        response = MaIAResponse("Сейчас не могу ответить.", PersonaType.QUANT, None)
        tracker = launcher.mabuy_service.usage_tracker
        with patch.object(launcher.maia_copilot, "generate_response", AsyncMock(return_value=response)), \
                patch.object(tracker, "increment_ai_usage") as spent:
            message = make_message("/ask Что такое funding?")
            await launcher.cmd_ask(message)
        self.assertIn("не могу ответить", message.answer.call_args[0][0])
        spent.assert_not_called()

    async def test_answer_is_escaped_before_it_is_sent_as_html(self):
        response = MaIAResponse("Стоп < входа & точка", PersonaType.QUANT, "groq")
        with patch.object(launcher.maia_copilot, "generate_response", AsyncMock(return_value=response)), \
                patch.object(launcher.mabuy_service.usage_tracker, "increment_ai_usage") as spent, \
                patch("src.infrastructure.audio.voice_synthesizer.MaIAVoiceSynthesizer.synthesize_speech", AsyncMock(return_value=None)):
            message = make_message("/ask Где стоп?")
            await launcher.cmd_ask(message)
        self.assertIn("Стоп &lt; входа &amp; точка", message.answer.call_args[0][0])
        spent.assert_called_once()

    async def test_commands_reach_their_handlers(self):
        for text, handler in {
            "/start": "cmd_start", "/risk 100 95": "cmd_risk", "/deposit 500": "cmd_deposit", "/journal": "cmd_journal",
            "/discipline": "cmd_discipline", "/habits": "cmd_habits", "/predict BTC": "cmd_removed",
            "/autotrade_submit key secret": "cmd_removed", "/unknown": "fallback_text", "привет": "fallback_text",
        }.items():
            with self.subTest(text=text):
                message = Message(message_id=1, date=0, chat=Chat(id=1, type="private"), from_user=USER, text=text)
                self.assertEqual(await route(message), handler)

    async def test_buttons_of_the_menu_and_of_old_messages_have_handlers(self):
        shown = [
            launcher.get_keyboard(str(USER.id)), launcher.get_persona_keyboard(PersonaType.QUANT), launcher.get_lang_keyboard(),
            launcher.convert_dict_markup_to_aiogram(launcher.mabuy_service.handle_deposit(str(USER.id))[1]),
            launcher.convert_dict_markup_to_aiogram(launcher.mabuy_service.handle_calc_risk(str(USER.id))[1]),
            launcher.convert_dict_markup_to_aiogram(launcher.mabuy_service.handle_discipline_dashboard(str(USER.id))[1]),
            launcher.convert_dict_markup_to_aiogram(launcher.mabuy_service.handle_habits(str(USER.id))[1]),
            launcher.convert_dict_markup_to_aiogram(launcher.mabuy_service.handle_habit_statistics(str(USER.id))[1]),
            launcher.convert_dict_markup_to_aiogram(launcher.mabuy_service.handle_journal(str(USER.id))[1]),
        ]
        current = {b.callback_data for kb in shown if kb for row in kb.inline_keyboard for b in row if b.callback_data}
        for data in current:
            with self.subTest(data=data):
                self.assertNotIn(await route(make_button(data)), (None, "cmd_removed"))
        for data in ("/predict BTC 1h", "/predict_btc", "copy_order:BTC:1h", "/subscribe"):
            with self.subTest(data=data):
                self.assertEqual(await route(make_button(data)), "cmd_removed")


if __name__ == "__main__":
    unittest.main()
