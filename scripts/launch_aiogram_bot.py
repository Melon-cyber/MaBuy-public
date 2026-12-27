"""
Telegram bot of the MaBuy assistant (aiogram).
Risk calculator, discipline journal, diary, habits and the MaIA companion. No forecasts, no signals, no trading.
"""
import os
import sys
import html
import asyncio
import logging
import time
import uuid

# Ensure src is on Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.types import (
    BotCommand,
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    MenuButtonWebApp,
    Message,
    WebAppInfo,
)

from src.presentation.telegram_bot.bot import MaBuyTelegramBot
from src.presentation.telegram_bot.formatter import TelegramMessageFormatter
from src.infrastructure.llm import (
    MaIACopilotEngine,
    PersonaType,
    PERSONA_METADATA,
    OLED_EXPRESSIONS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("MaBuyAiogramBot")

# Define Router
router = Router()

def load_env_file(env_path=".env"):
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip()

load_env_file()

mabuy_service = MaBuyTelegramBot()
maia_copilot = MaIACopilotEngine()
user_persona_map: dict[str, PersonaType] = {}

async def get_effective_user_persona(user_id: str) -> PersonaType:
    if user_id in user_persona_map:
        return user_persona_map[user_id]
    try:
        saved = await asyncio.to_thread(mabuy_service.usage_tracker.get_user_persona, user_id, "quant")
        if saved:
            p = PersonaType(saved.lower().strip())
            user_persona_map[user_id] = p
            return p
    except Exception:
        pass
    user_persona_map[user_id] = PersonaType.QUANT
    return PersonaType.QUANT

def convert_dict_markup_to_aiogram(raw_markup: dict):
    if not raw_markup:
        return None
    inline_kb = []
    for row in raw_markup.get("inline_keyboard", []):
        kb_row = []
        for btn in row:
            if "web_app" in btn:
                kb_row.append(InlineKeyboardButton(text=btn["text"], web_app=WebAppInfo(url=btn["web_app"]["url"])))
            else:
                kb_row.append(InlineKeyboardButton(text=btn["text"], callback_data=btn["callback_data"]))
        inline_kb.append(kb_row)
    return InlineKeyboardMarkup(inline_keyboard=inline_kb)

def get_keyboard(user_id: str) -> InlineKeyboardMarkup:
    lang = mabuy_service.get_user_language(user_id)
    return convert_dict_markup_to_aiogram(TelegramMessageFormatter.get_inline_keyboard_markup(lang=lang))

def get_lang_keyboard(lang: str = "ru") -> InlineKeyboardMarkup:
    return convert_dict_markup_to_aiogram(TelegramMessageFormatter.get_language_selection_markup(lang=lang))

async def show(event, text: str, markup: InlineKeyboardMarkup = None):
    """Answers a command with a new message. After a button press the message with the button is updated instead."""
    if isinstance(event, CallbackQuery):
        try:
            await event.message.edit_text(text, reply_markup=markup, parse_mode=ParseMode.HTML, disable_web_page_preview=True)
        except Exception:
            await event.message.answer(text, reply_markup=markup, parse_mode=ParseMode.HTML, disable_web_page_preview=True)
    else:
        await event.answer(text, reply_markup=markup, parse_mode=ParseMode.HTML, disable_web_page_preview=True)

def command_args(event) -> str:
    """Text after the command, both for messages ("/risk 1 2") and buttons with the same data."""
    raw = event.data if isinstance(event, CallbackQuery) else event.text
    parts = (raw or "").split(maxsplit=1)
    return parts[1] if len(parts) > 1 else ""

async def show_card(event, handler, *args, notice: str = None, alert: bool = False):
    """Runs a service method that returns (text, markup) and shows the result. The notice pops up after a button press."""
    if isinstance(event, CallbackQuery):
        await event.answer(notice, show_alert=alert)
    text, raw_markup = await asyncio.to_thread(handler, str(event.from_user.id), *args)
    await show(event, text, convert_dict_markup_to_aiogram(raw_markup))

@router.message(Command("start"))
@router.callback_query(F.data.in_({"/start", "start", "main_menu"}))
async def cmd_start(event):
    user_id = str(event.from_user.id)
    if isinstance(event, CallbackQuery):
        await event.answer()
    reply = await asyncio.to_thread(mabuy_service.handle_start, user_id)
    await show(event, reply, get_keyboard(user_id))

@router.message(Command("help"))
@router.callback_query(F.data.in_({"/help", "help"}))
async def cmd_help(event):
    user_id = str(event.from_user.id)
    if isinstance(event, CallbackQuery):
        await event.answer()
    reply = await asyncio.to_thread(mabuy_service.handle_help, user_id)
    await show(event, reply, get_keyboard(user_id))

@router.message(Command("language"))
@router.callback_query(F.data.in_({"/language", "language"}))
async def cmd_language(event):
    if isinstance(event, CallbackQuery):
        await event.answer()
    lang = await asyncio.to_thread(mabuy_service.get_user_language, str(event.from_user.id))
    await show(event, "🌐 <b>Выберите язык интерфейса / Select Interface Language:</b>", get_lang_keyboard(lang))

@router.callback_query(F.data.startswith("set_lang_"))
async def cq_set_lang(callback: CallbackQuery):
    user_id = str(callback.from_user.id)
    lang = "ru" if callback.data == "set_lang_ru" else "en"
    await asyncio.to_thread(mabuy_service.set_user_language, user_id, lang)
    await callback.answer("✅ Русский 🇷🇺" if lang == "ru" else "✅ English 🇬🇧", show_alert=False)
    reply = await asyncio.to_thread(mabuy_service.handle_start, user_id)
    await show(callback, reply, get_keyboard(user_id))

@router.message(Command("risk", "calc_risk", "risk_calc", "audit"))
@router.callback_query(F.data.startswith(("/risk", "/calc_risk", "/audit")))
async def cmd_risk(event):
    # Buttons only open the instructions: old ones carry a deposit and a coin instead of prices.
    args = command_args(event) if isinstance(event, Message) else ""
    await show_card(event, mabuy_service.handle_calc_risk, args)

@router.message(Command("deposit", "депозит", "balance", "баланс", "capital"))
@router.callback_query(F.data.in_({"/deposit", "deposit", "set_deposit", "/депозит"}))
async def cmd_deposit(event):
    await show_card(event, mabuy_service.handle_deposit, command_args(event))

@router.callback_query(F.data.startswith("set_dep_"))
async def cq_set_deposit(callback: CallbackQuery):
    try:
        amount = float(callback.data.replace("set_dep_", ""))
    except ValueError:
        amount = 1000.0
    await show_card(callback, mabuy_service.set_user_deposit, amount)

@router.message(Command("discipline", "psychology"))
@router.callback_query(F.data.in_({"/discipline", "discipline"}))
async def cmd_discipline(event):
    await show_card(event, mabuy_service.handle_discipline_dashboard)

@router.callback_query(F.data.startswith("/log_tilt "))
async def cq_log_tilt(callback: CallbackQuery):
    await show_card(callback, mabuy_service.handle_log_tilt, command_args(callback), notice="📝 Запись внесена в журнал")

@router.callback_query(F.data == "/tilt_cooldown")
async def cq_tilt_cooldown(callback: CallbackQuery):
    await show_card(callback, mabuy_service.handle_tilt_cooldown, notice="🛑 Пауза 45 минут. Отойди от графика.", alert=True)

@router.message(Command("habit", "habits"))
@router.message(F.text.lower().in_({"habit", "habits", "привычки"}))
@router.callback_query(F.data.in_({"/habit", "/habits", "habit"}))
async def cmd_habits(event):
    await show_card(event, mabuy_service.handle_habits)

@router.callback_query(F.data.startswith("/habit_toggle "))
async def cb_habit_toggle(call: CallbackQuery):
    await show_card(call, mabuy_service.handle_habit_toggle, command_args(call), notice="Отмечено! 🔥")

@router.callback_query(F.data == "/habit_sprint")
async def cb_habit_sprint(call: CallbackQuery):
    await call.answer("Запуск спринта! ⚡️")
    user_id = str(call.from_user.id)
    lang = mabuy_service.get_user_language(user_id)
    if lang == "ru":
        msg = (
            "⚡️ <b>45-МИНУТНЫЙ ДИП-ВОРК СПРИНТ</b> 🔥\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            "🧠 <b>Фокус:</b> 45 минут чистой концентрации без отвлечений!\n"
            "🎯 <b>Задачи:</b> SAT Math / IELTS Writing / ML код.\n\n"
            "💡 <i>Поставь таймер на телефоне и убери всё лишнее.</i>"
        )
    else:
        msg = (
            "⚡️ <b>45-MIN DEEP WORK SPRINT</b> 🔥\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            "🧠 <b>Focus:</b> 45 minutes of pure uninterrupted work!\n"
            "🎯 <b>Targets:</b> SAT Math / IELTS Writing / ML code.\n\n"
            "💡 <i>Set a timer on your phone and put everything else away.</i>"
        )
    text, raw_markup = await asyncio.to_thread(mabuy_service.handle_habits, user_id)
    kb = convert_dict_markup_to_aiogram(raw_markup)
    await call.message.answer(msg, reply_markup=kb, parse_mode="HTML")

@router.message(Command("journal", "diary"))
@router.message(F.text.lower().in_({"journal", "дневник", "память"}))
@router.callback_query(F.data.in_({"/journal", "journal"}))
async def cmd_journal(event):
    await show_card(event, mabuy_service.handle_journal)

@router.message(Command("broadcast"))
async def cmd_broadcast(message: Message):
    user_id = str(message.from_user.id)
    if not mabuy_service.is_admin(user_id):
        await message.answer("🚫 Доступ запрещен.")
        return
        
    parts = message.text.split(maxsplit=1)
    if len(parts) < 2:
        await message.answer("⚠️ Использование: /broadcast <сообщение>")
        return
        
    text = parts[1]
    all_users = mabuy_service.usage_tracker.get_all_users()
    
    await message.answer(f"📢 Начинаю рассылку для {len(all_users)} пользователей...")
    
    success_count = 0
    for uid in all_users:
        try:
            await message.bot.send_message(
                chat_id=uid, 
                text=f"📢 <b>СИСТЕМНОЕ УВЕДОМЛЕНИЕ:</b>\n\n{text}", 
                parse_mode="HTML"
            )
            success_count += 1
            await asyncio.sleep(0.05)
        except Exception as e:
            logger.error(f"Failed to broadcast to {uid}: {e}")
            
    await message.answer(f"✅ Рассылка завершена! Доставлено: {success_count}/{len(all_users)}")

def get_persona_keyboard(current_persona: PersonaType):
    buttons = [
        [
            InlineKeyboardButton(
                text=f"{'✅ ' if current_persona == PersonaType.QUANT else ''}👔 Квант (Риск)", 
                callback_data="set_persona_quant"
            ),
            InlineKeyboardButton(
                text=f"{'✅ ' if current_persona == PersonaType.ZEN else ''}🧘 Дзен (Наставник)", 
                callback_data="set_persona_zen"
            )
        ],
        [
            InlineKeyboardButton(
                text=f"{'✅ ' if current_persona == PersonaType.TSUNDERE else ''}🗡 Цундере (Строгая)", 
                callback_data="set_persona_tsundere"
            ),
            InlineKeyboardButton(
                text=f"{'✅ ' if current_persona == PersonaType.YANDERE else ''}🩸 Яндере (Одержимая)", 
                callback_data="set_persona_yandere"
            )
        ],
        [
            InlineKeyboardButton(
                text=f"{'✅ ' if current_persona == PersonaType.TITAN else ''}🤖 Titan (ИИ 2077)", 
                callback_data="set_persona_titan"
            )
        ],
        [
            InlineKeyboardButton(text="💬 Задать вопрос (/ask)", callback_data="/ask"),
            InlineKeyboardButton(text="🏠 Главное меню", callback_data="/start")
        ]
    ]
    return InlineKeyboardMarkup(inline_keyboard=buttons)

@router.message(Command("persona"))
@router.message(Command("maia"))
@router.callback_query(F.data.in_({"/persona", "persona", "/maia", "maia"}))
async def cmd_persona(event):
    user_id = str(event.from_user.id)
    if isinstance(event, CallbackQuery):
        await event.answer()
    
    saved_persona = await asyncio.to_thread(mabuy_service.usage_tracker.get_user_persona, user_id, "quant")
    try:
        current_persona = PersonaType(saved_persona)
    except ValueError:
        current_persona = PersonaType.QUANT
    user_persona_map[user_id] = current_persona
    
    meta = PERSONA_METADATA[current_persona]
    oled = OLED_EXPRESSIONS[current_persona]["neutral"]
    
    reply = (
        f"✨ <b>MaIA, ИИ-компаньон</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"📱 <b>Характер сейчас:</b> <b>{meta['name']}</b> ({meta['badge']})\n"
        f"📟 <code>{oled}</code>\n\n"
        f"<i>{meta['description']}</i>\n\n"
        f"🎭 <b>Выбери характер:</b>\n"
        f"• 👔 <b>Квант</b>: строгий риск-менеджер.\n"
        f"• 🧘 <b>Дзен</b>: спокойный наставник.\n"
        f"• 🗡 <b>Цундере</b>: ругает за большие плечи («Не смей входить без стопа, бака!»).\n"
        f"• 🩸 <b>Яндере</b>: одержимо бережёт депозит.\n"
        f"• 🤖 <b>Titan</b>: бортовой компьютер из будущего.\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"💡 <i>Вопрос можно задать командой <code>/ask</code> или просто текстом. Прогнозов MaIA не даёт.</i>"
    )
    await show(event, reply, get_persona_keyboard(current_persona))

@router.callback_query(F.data.startswith("set_persona_"))
async def cq_set_persona(callback: CallbackQuery):
    user_id = str(callback.from_user.id)
    persona_code = callback.data.replace("set_persona_", "").strip()
    try:
        new_persona = PersonaType(persona_code)
    except ValueError:
        new_persona = PersonaType.QUANT
    
    user_persona_map[user_id] = new_persona
    await asyncio.to_thread(mabuy_service.usage_tracker.set_user_persona, user_id, new_persona.value)
    meta = PERSONA_METADATA[new_persona]
    oled = OLED_EXPRESSIONS[new_persona]["neutral"]
    
    await callback.answer(f"✅ Установлен характер: {meta['name']}!", show_alert=False)
    
    reply = (
        f"✨ <b>Характер MaIA: {meta['name']}</b> ({meta['badge']})\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"📟 <code>{oled}</code>\n\n"
        f"💬 <i>\"{meta['sample_greeting']}\"</i>\n\n"
        f"💡 <i>Спроси, например: <code>/ask Как перестать отыгрываться?</code></i>"
    )
    await show(callback, reply, get_persona_keyboard(new_persona))

@router.message(Command("terms", "disclaimer"))
@router.callback_query(F.data.in_({"/terms", "terms", "/disclaimer", "disclaimer"}))
async def cmd_terms_and_disclaimer(event):
    if isinstance(event, CallbackQuery):
        await event.answer()
    terms_text = (
        "⚖️ <b>Условия и риски MaBuy</b>\n"
        "━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "<b>1. Что это.</b> Учебный помощник: расчёт риска, учебный счёт, журнал и привычки. "
        "MaBuy не брокер, не инвестиционный советник и не управляет деньгами.\n\n"
        "<b>2. Чего здесь нет.</b> Прогнозов цены, сигналов и автоматической торговли. "
        "Расчёты и ответы ИИ не являются инвестиционной рекомендацией.\n\n"
        "<b>3. Риск.</b> На фьючерсах с плечом можно потерять весь депозит. Решения и их последствия остаются за тобой.\n\n"
        "<b>4. Точность.</b> Комиссии, проскальзывание и цена ликвидации посчитаны приблизительно. "
        "Перед сделкой сверяй их с биржей."
    )
    await show(event, terms_text, get_keyboard(str(event.from_user.id)))

async def send_safe_long_message(target_msg, text: str, reply_markup=None, disable_web_page_preview: bool = True):
    """Safely delivers arbitrarily long text messages without hitting Telegram's 4096 character limit."""
    if len(text) <= 3950:
        await target_msg.answer(text, reply_markup=reply_markup, disable_web_page_preview=disable_web_page_preview)
        return

    paragraphs = text.split("\n\n")
    current_chunk = ""
    chunks = []
    for p in paragraphs:
        if len(current_chunk) + len(p) + 2 < 3800:
            current_chunk = f"{current_chunk}\n\n{p}" if current_chunk else p
        else:
            if current_chunk:
                chunks.append(current_chunk)
            if len(p) > 3800:
                for i in range(0, len(p), 3800):
                    chunks.append(p[i:i+3800])
                current_chunk = ""
            else:
                current_chunk = p
    if current_chunk:
        chunks.append(current_chunk)

    for i, ch in enumerate(chunks):
        is_last = (i == len(chunks) - 1)
        kb = reply_markup if is_last else None
        await target_msg.answer(ch, reply_markup=kb, disable_web_page_preview=disable_web_page_preview)

async def ask_maia(message: Message, question: str):
    """Sends the question to MaIA and answers with text and, when speech works, a voice note."""
    user_id = str(message.from_user.id)
    active_persona = await get_effective_user_persona(user_id)
    tracker = mabuy_service.usage_tracker

    allowed, used_count, max_limit = await asyncio.to_thread(tracker.can_user_query_ai, user_id)
    if not allowed:
        await message.answer(f"⚠️ На сегодня вопросы к MaIA закончились ({used_count} из {max_limit}). Завтра можно продолжить.")
        return

    try:
        await message.bot.send_chat_action(chat_id=message.chat.id, action="typing")
    except Exception:
        pass

    deposit = await asyncio.to_thread(tracker.get_user_deposit, user_id, None)
    try:
        response = await maia_copilot.generate_response(
            query=question, persona=active_persona, user_deposit=deposit, session_id=user_id
        )
        kb = InlineKeyboardMarkup(inline_keyboard=[[
            InlineKeyboardButton(text="🎭 Сменить характер", callback_data="/persona"),
            InlineKeyboardButton(text="🏠 Главное меню", callback_data="/start"),
        ]])
        await send_safe_long_message(message, html.escape(response.text, quote=False), reply_markup=kb)
    except Exception as e:
        logger.error(f"Error in MaIA /ask: {e}", exc_info=True)
        await message.answer("⚠️ Не удалось получить ответ от MaIA. Попробуй ещё раз через несколько секунд.")
        return
    if response.provider_used is None:
        return

    await asyncio.to_thread(tracker.increment_ai_usage, user_id)
    try:
        from src.infrastructure.audio.voice_synthesizer import MaIAVoiceSynthesizer
        audio_path = await MaIAVoiceSynthesizer().synthesize_speech(
            text=response.text, persona=active_persona.value, lang="ru"
        )
        if audio_path and os.path.exists(audio_path):
            await message.answer_voice(
                voice=FSInputFile(audio_path),
                caption=f"🎙 <b>Голос MaIA ({PERSONA_METADATA[active_persona]['name']})</b>",
                parse_mode=ParseMode.HTML,
            )
    except Exception as voice_err:
        logger.error(f"Failed to send voice note: {voice_err}", exc_info=True)

@router.message(Command("ask"))
@router.callback_query(F.data.in_({"/ask", "ask", "/ask_help"}))
async def cmd_ask(event):
    question = command_args(event)
    if question and isinstance(event, Message):
        await ask_maia(event, question)
        return
    if isinstance(event, CallbackQuery):
        await event.answer()
    meta = PERSONA_METADATA[await get_effective_user_persona(str(event.from_user.id))]
    help_msg = (
        f"✨ <b>MaIA, ИИ-компаньон</b> ({meta['name']})\n"
        f"━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Спроси о риске, дисциплине или термине:\n"
        f"• <code>/ask Опасно ли брать плечо 20x?</code>\n"
        f"• <code>/ask Как перестать отыгрываться после убытка?</code>\n"
        f"• <code>/ask Что такое funding?</code>\n\n"
        f"<i>Цен и новостей MaIA не видит, прогнозов и сигналов не даёт.</i>"
    )
    kb = InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="📐 Рассчитать риск", callback_data="/risk")],
        [InlineKeyboardButton(text="🎭 Сменить характер", callback_data="/persona")],
    ])
    await show(event, help_msg, kb)

@router.message(Command("stats_habits", "analytics", "habit_stats"))
async def cmd_stats_habits(message: Message):
    period = command_args(message).lower().strip()
    await show_card(message, mabuy_service.handle_habit_statistics, period if period in ("week", "month", "year") else "week")

@router.callback_query(F.data.startswith("stats_period_"))
async def cq_stats_period(callback: CallbackQuery):
    period = callback.data.replace("stats_period_", "").strip()
    await show_card(callback, mabuy_service.handle_habit_statistics, period if period in ("week", "month", "year") else "week")

@router.message(F.voice)
async def handle_incoming_voice(message: Message):
    user_id = str(message.from_user.id)
    voice = message.voice
    duration = voice.duration if voice else 0
    
    vault_media_dir = os.path.join("data", "vault", "media")
    os.makedirs(vault_media_dir, exist_ok=True)
    
    ext = ".ogg"
    file_name = f"voice_{user_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}{ext}"
    dest_file = os.path.join(vault_media_dir, file_name)
    
    try:
        await message.bot.download(voice, destination=dest_file)
        audio_url = f"/vault/media/{file_name}"
        
        card_text, markup_dict = await asyncio.to_thread(
            mabuy_service.handle_save_voice_note,
            user_id,
            audio_url,
            duration
        )
        kb = convert_dict_markup_to_aiogram(markup_dict)
        await message.answer(card_text, reply_markup=kb, parse_mode=ParseMode.HTML, disable_web_page_preview=True)
    except Exception as e:
        logger.error(f"Failed to process voice note from {user_id}: {e}", exc_info=True)
        await message.answer("⚠️ Ошибка сохранения голосовой мысли в Дневник. Попробуйте еще раз.")

@router.message(F.audio)
async def handle_incoming_audio(message: Message):
    user_id = str(message.from_user.id)
    audio = message.audio
    duration = audio.duration if audio else 0
    
    vault_media_dir = os.path.join("data", "vault", "media")
    os.makedirs(vault_media_dir, exist_ok=True)
    
    ext = os.path.splitext(audio.file_name or "audio.mp3")[1] or ".mp3"
    file_name = f"audio_{user_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}{ext}"
    dest_file = os.path.join(vault_media_dir, file_name)
    
    try:
        await message.bot.download(audio, destination=dest_file)
        audio_url = f"/vault/media/{file_name}"
        
        card_text, markup_dict = await asyncio.to_thread(
            mabuy_service.handle_save_voice_note,
            user_id,
            audio_url,
            duration
        )
        kb = convert_dict_markup_to_aiogram(markup_dict)
        await message.answer(card_text, reply_markup=kb, parse_mode=ParseMode.HTML, disable_web_page_preview=True)
    except Exception as e:
        logger.error(f"Failed to process audio file from {user_id}: {e}", exc_info=True)
        await message.answer("⚠️ Ошибка сохранения аудио в Дневник.")

REMOVED_COMMANDS = (
    "predict", "предикт", "прогноз", "predict_btc", "predict_eth", "predict_sol", "alerts", "add_alert", "del_alert",
    "add_all_alerts", "trackrecord", "winrate", "stats_winrate", "wincard", "counter", "stats", "promo", "promopost",
    "subscribe", "buy", "tier", "ref", "autotrade", "autotrade_submit", "virtual_pnl", "pnl", "demo", "leaderboard",
    "top", "cup", "flow", "radar", "positions", "derivatives", "onchain", "regimes", "forward_status", "regime_quotas",
    "matrix", "portfolio",
)
# Buttons of old messages keep these callback data.
REMOVED_BUTTONS = tuple(f"/{name}" for name in REMOVED_COMMANDS) + ("/ask_btc", "/ask_sizing", "paper_open:", "copy_order:", "view_pro:", "view_novice:", "portfolio_preset:")

@router.message(Command(*REMOVED_COMMANDS))
@router.callback_query(F.data.startswith(REMOVED_BUTTONS))
async def cmd_removed(event):
    """Commands of the old version. Keys sent with /autotrade_submit are not read or stored."""
    if isinstance(event, CallbackQuery):
        await event.answer()
    target = event.message if isinstance(event, CallbackQuery) else event
    await target.answer(
        "Этой функции больше нет: MaBuy не даёт прогнозов и сигналов и не торгует. Посчитать риск можно командой /risk.",
        reply_markup=get_keyboard(str(event.from_user.id)),
    )

@router.message(F.text)
async def fallback_text(message: Message):
    if message.text.startswith("/"):
        await cmd_help(message)
    else:
        await ask_maia(message, message.text.strip())

async def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token or "example" in token:
        logger.error("Invalid TELEGRAM_BOT_TOKEN in .env")
        return

    # Set ParseMode to HTML globally
    bot = Bot(token=token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(router)

    await bot.set_my_commands([
        BotCommand(command="start", description="⚡ Главное меню"),
        BotCommand(command="risk", description="📐 Размер позиции по входу и стопу"),
        BotCommand(command="deposit", description="💵 Депозит для расчётов"),
        BotCommand(command="discipline", description="📓 Журнал дисциплины"),
        BotCommand(command="journal", description="📖 Дневник"),
        BotCommand(command="habits", description="🎯 Привычки"),
        BotCommand(command="ask", description="💬 Спросить MaIA"),
        BotCommand(command="help", description="ℹ️ Справка"),
    ])

    try:
        menu_url = os.environ.get("MAINVEST_WEBAPP_URL", "https://mabuy.vercel.app")
        await bot.set_chat_menu_button(menu_button=MenuButtonWebApp(text="🧮 MaBuy", web_app=WebAppInfo(url=menu_url)))
    except Exception as e:
        logger.warning(f"Could not set chat menu button: {e}")

    logger.info("Starting the bot...")
    # Drop pending updates to avoid spamming on start
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
