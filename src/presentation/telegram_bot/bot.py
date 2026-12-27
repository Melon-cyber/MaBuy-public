import os
import time
import datetime
import logging
from typing import Dict, Any, Optional, Tuple

from src.domain.services.access_policy import AccessPolicyService
from src.domain.services.anti_tilt_journal import AntiTiltJournalService, JournalEntry
from src.domain.services.risk_plan import build_risk_plan
from src.infrastructure.persistence.sqlite_tracker import SQLiteTracker
from src.presentation.telegram_bot.formatter import TelegramMessageFormatter

logger = logging.getLogger(__name__)


class MaBuyTelegramBot:
    """
    Telegram bot service of the MaBuy assistant: risk calculator, discipline journal, diary and habits.
    It gives no forecasts or signals and cannot place orders.
    """

    def __init__(self):
        self.access_policy_service = AccessPolicyService()
        self.usage_tracker = SQLiteTracker()
        self.anti_tilt_service = AntiTiltJournalService()
        self.formatter = TelegramMessageFormatter()
        # Address of the habits page of the API (/habits). Without it the bot shows no button for that page.
        self.habits_url = os.getenv("HABITS_WEBAPP_URL", "").strip()

    def is_admin(self, user_id: str) -> bool:
        return self.access_policy_service.is_admin(user_id)

    def get_user_language(self, user_id: str) -> str:
        return self.usage_tracker.get_user_language(user_id)

    def set_user_language(self, user_id: str, lang: str) -> str:
        clean_lang = "en" if lang.lower().startswith("en") else "ru"
        self.usage_tracker.set_user_language(str(user_id), clean_lang)
        if clean_lang == "ru":
            return "✅ <b>Язык изменён на русский.</b>\n\nНажми <b>/start</b> или выбери команду из меню ниже."
        return "✅ <b>Language set to English.</b>\n\nSend <b>/start</b> or select a command below."

    def handle_start_greeting(self, user_id: str) -> Tuple[str, Dict[str, Any]]:
        msg = "⚡ <b>MaBuy</b>\n━━━━━━━━━━━━━━━━━━━━━━\n🌐 <b>Выберите язык / Choose language:</b>"
        return msg, self.formatter.get_language_selection_markup()

    def handle_start(self, user_id: str) -> str:
        if self.get_user_language(user_id) == "ru":
            return (
                "⚡ <b>MaBuy: помощник трейдера</b>\n"
                "━━━━━━━━━━━━━━━━━━━━━━\n"
                "🧮 <b>Риск:</b> размер позиции, при котором стоп стоит не больше, чем ты готов потерять.\n"
                "📓 <b>Дисциплина:</b> журнал решений и пауза после срыва.\n"
                "🎯 <b>Привычки и дневник:</b> задачи на день и голосовые заметки.\n\n"
                "Учебный счёт на живых ценах и журнал сделок открываются кнопкой ниже.\n\n"
                "<i>Бот не предсказывает цену, не даёт сигналов и не торгует за тебя.</i>"
            )
        return (
            "⚡ <b>MaBuy: trader's assistant</b>\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            "🧮 <b>Risk:</b> a position size at which the stop costs no more than you accept to lose.\n"
            "📓 <b>Discipline:</b> a log of your decisions and a pause after a slip.\n"
            "🎯 <b>Habits and diary:</b> daily tasks and voice notes.\n\n"
            "The paper account on live prices and the trade journal open with the button below.\n\n"
            "<i>The bot does not predict prices, gives no signals and does not trade for you.</i>"
        )

    def handle_help(self, user_id: str) -> str:
        if self.get_user_language(user_id) == "ru":
            text = (
                "⚡ <b>Команды MaBuy</b>\n"
                "━━━━━━━━━━━━━━━━━━━━━━\n"
                "• <code>/risk 60000 58800</code>: размер позиции по входу и стопу\n"
                "• <code>/deposit 1000</code>: депозит для расчётов\n"
                "• <code>/discipline</code>: журнал дисциплины\n"
                "• <code>/journal</code>: дневник и голосовые заметки\n"
                "• <code>/habits</code>: привычки на сегодня\n"
                "• <code>/stats_habits</code>: статистика привычек\n"
                "• <code>/ask вопрос</code>: поговорить с MaIA\n"
                "• <code>/persona</code>: характер MaIA\n"
                "• <code>/language</code>: язык\n"
                "• <code>/terms</code>: условия и риски"
            )
            if self.is_admin(user_id):
                text += "\n\n⚙️ <b>Владелец:</b> <code>/broadcast текст</code>, рассылка всем"
            return text
        text = (
            "⚡ <b>MaBuy commands</b>\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            "• <code>/risk 60000 58800</code>: position size from an entry and a stop\n"
            "• <code>/deposit 1000</code>: deposit used in calculations\n"
            "• <code>/discipline</code>: discipline journal\n"
            "• <code>/journal</code>: diary and voice notes\n"
            "• <code>/habits</code>: today's habits\n"
            "• <code>/stats_habits</code>: habit statistics\n"
            "• <code>/ask question</code>: talk to MaIA\n"
            "• <code>/persona</code>: MaIA's character\n"
            "• <code>/language</code>: language\n"
            "• <code>/terms</code>: terms and risks"
        )
        if self.is_admin(user_id):
            text += "\n\n⚙️ <b>Owner:</b> <code>/broadcast text</code>, message everyone"
        return text

    def handle_deposit(self, user_id: str, args_str: str = "") -> tuple[str, Dict[str, Any]]:
        """Shows the deposit used in risk calculations, or saves a new one."""
        parts = args_str.strip().split()
        if parts:
            try:
                amount = float(parts[0].replace("$", "").replace(",", "."))
                if 0 < amount < float("inf"):
                    return self.set_user_deposit(user_id, amount)
            except ValueError:
                pass
        lang = self.get_user_language(user_id)
        current_dep = self.usage_tracker.get_user_deposit(user_id, default=1000.0)
        return self.formatter.format_deposit_menu(current_dep, lang=lang), self.formatter.get_deposit_keyboard(current_dep, lang=lang)

    def set_user_deposit(self, user_id: str, amount_usd: float) -> tuple[str, Dict[str, Any]]:
        """Saves the deposit and returns a confirmation card."""
        lang = self.get_user_language(user_id)
        saved = self.usage_tracker.set_user_deposit(user_id, amount_usd)
        msg = (
            f"✅ <b>Депозит для расчётов: ${saved:,.2f}</b>\n\nТеперь посчитай сделку: <code>/risk вход стоп</code>"
            if lang == "ru" else
            f"✅ <b>Deposit for calculations: ${saved:,.2f}</b>\n\nNow size a trade: <code>/risk entry stop</code>"
        )
        return msg, self.formatter.get_deposit_keyboard(saved, lang=lang)

    def handle_calc_risk(self, user_id: str, args_str: str = "") -> tuple[str, Dict[str, Any]]:
        """/risk ENTRY STOP [RISK %] [TARGET]: position size for the saved deposit."""
        lang = self.get_user_language(user_id)
        deposit = self.usage_tracker.get_user_deposit(user_id, default=1000.0)
        markup = self.formatter.get_risk_keyboard(lang=lang)
        parts = args_str.replace("%", "").replace("$", "").replace(",", ".").split()
        if not parts:
            return self.formatter.format_risk_help(deposit, lang=lang), markup
        try:
            numbers = [float(part) for part in parts]
            if not 2 <= len(numbers) <= 4:
                raise ValueError("wrong_count")
        except ValueError:
            return self.formatter.format_risk_help(deposit, lang=lang, failed=True), markup
        try:
            plan = build_risk_plan(
                deposit, numbers[0], numbers[1],
                risk_percent=numbers[2] if len(numbers) > 2 else 1.0,
                target=numbers[3] if len(numbers) > 3 else None,
            )
        except ValueError as reason:
            return self.formatter.format_risk_error(str(reason), lang=lang), markup
        return self.formatter.format_risk_plan(plan, lang=lang), markup

    # =========================================================================
    # --- HABIT TRACKER, FOCUS SPRINT & PRIVATE VAULT TELEGRAM METHODS ---
    # =========================================================================

    def handle_habits(self, user_id: str, date_str: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """Handles /habit command, returning today's interactive checklist & WebApp button."""
        user_str = str(user_id)
        lang = self.get_user_language(user_str)
        status_data = self.usage_tracker.get_today_habits_status(user_str, date_str)
        text = self.formatter.format_habits_overview(status_data, lang=lang)
        markup = self.formatter.get_habits_inline_keyboard(status_data, webapp_url=self.habits_url, lang=lang)
        return text, markup

    def handle_habit_toggle(self, user_id: str, habit_id: str) -> Tuple[str, Dict[str, Any]]:
        """Toggles habit checkmark in 1 tap via inline button and recalculates progress & XP."""
        user_str = str(user_id)
        self.usage_tracker.log_habit_action(user_str, habit_id)
        return self.handle_habits(user_str)

    def handle_habit_statistics(self, user_id: str, period: str = "week") -> Tuple[str, Dict[str, Any]]:
        """Handles /stats_habits and period switching (week, month, year) with AI Quant Coach."""
        user_str = str(user_id)
        lang = self.get_user_language(user_str)
        stats_data = self.usage_tracker.get_habits_statistics(user_str, period=period, lang=lang)
        text = self.formatter.format_habit_statistics(stats_data, period=period, lang=lang)
        markup = self.formatter.get_habit_stats_keyboard(period=period, webapp_url=self.habits_url, lang=lang)
        return text, markup

    def _diary_page_row(self, lang: str) -> list:
        """Button of the diary page, only when its address is configured."""
        if not self.habits_url:
            return []
        text = "📖 Открыть дневник" if lang == "ru" else "📖 Open the diary"
        return [[{"text": text, "web_app": {"url": self.habits_url}}]]

    def handle_save_voice_note(self, user_id: str, audio_path: str, duration: int = 0, date_str: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """Appends a voice note to the user's daily journal and returns confirmation card."""
        user_str = str(user_id)
        lang = self.get_user_language(user_str)
        target_date = date_str or datetime.date.today().isoformat()
        
        saved_entry = self.usage_tracker.append_journal_audio(
            user_id=user_str,
            date_str=target_date,
            audio_path=audio_path,
            duration=duration
        )
        tracks = saved_entry.get("audio_tracks", [])
        last_track = tracks[-1] if tracks else {"duration": duration, "label": "Голосовая заметка"}
        
        text = self.formatter.format_voice_saved_card(last_track, len(tracks), lang=lang)
        markup = {
            "inline_keyboard": self._diary_page_row(lang) + ([
                [{"text": "🎯 К привычкам", "callback_data": "/habit"}]
            ] if lang == "ru" else [
                [{"text": "🎯 View Habits", "callback_data": "/habit"}]
            ])
        }
        return text, markup

    def handle_journal(self, user_id: str) -> Tuple[str, Dict[str, Any]]:
        """Handles /journal command, giving quick status of memory album and WebApp launcher."""
        user_str = str(user_id)
        lang = self.get_user_language(user_str)
        entries = self.usage_tracker.get_journal_entries(user_str, limit=5)
        count = len(entries)
        
        if lang == "ru":
            msg = (
                f"🎙️ <b>ДНЕВНИК ВОСПОМИНАНИЙ & АЛЬБОМ ПАМЯТИ</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📖 <b>Сохранено записей:</b> <b>{count}</b>\n"
                f"🔒 <b>Защита:</b> Private Vault (Только для владельца)\n\n"
                f"<i>Записывайте голосовые мысли перед сном, инсайты в коде/SAT и фото в свой личный альбом:</i>"
            )
            markup = {
                "inline_keyboard": self._diary_page_row(lang) + [
                    [{"text": "📊 Статистика за неделю/месяц", "callback_data": "stats_period_week"}],
                    [{"text": "🎯 К привычкам", "callback_data": "/habit"}]
                ]
            }
        else:
            msg = (
                f"🎙️ <b>MEMORY VAULT & DAILY JOURNAL</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📖 <b>Saved Memories:</b> <b>{count}</b>\n"
                f"🔒 <b>Security:</b> Private Vault (Owner Only)\n\n"
                f"<i>Record voice notes, coding insights, and daily snapshots to your personal timeline:</i>"
            )
            markup = {
                "inline_keyboard": self._diary_page_row(lang) + [
                    [{"text": "📊 Weekly/Monthly Stats", "callback_data": "stats_period_week"}],
                    [{"text": "🎯 View Habits", "callback_data": "/habit"}]
                ]
            }
        return msg, markup

    def send_morning_focus_alert(self, user_id: str) -> Tuple[str, Dict[str, Any]]:
        """Generates the morning focus kickstart alert with today's priority targets."""
        user_str = str(user_id)
        lang = self.get_user_language(user_str)
        status_data = self.usage_tracker.get_today_habits_status(user_str)
        gam = status_data.get("gamification", {})
        rank = gam.get("rank", {})
        streak = gam.get("streak_current", 0)

        if lang == "ru":
            msg = (
                f"☀️ <b>ДОБРОЕ УТРО, {rank.get('title', 'ТИГР')}!</b> ⚡️\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"🔥 <b>Твой текущий стрик:</b> <b>{streak} дней подряд</b>\n"
                f"🎯 <b>План побед на сегодня:</b>\n"
                f"• 🧮 <b>SAT Math</b> — 30 мин (Khan Academy & Desmos)\n"
                f"• 📚 <b>IELTS Prep</b> — 30 мин (Writing & Speaking)\n"
                f"• 💻 <b>ML & AI Systems</b> — 45 мин Deep Work спринт\n"
                f"• 🏃 <b>Спорт & Активность</b> — 8000 шагов\n"
                f"• 😴 <b>Здоровый сон</b> — 8 часов\n\n"
                f"<i>Запускай первый спринт и держи огонь дисциплин горящим!</i> 🚀"
            )
        else:
            msg = (
                f"☀️ <b>GOOD MORNING, {rank.get('title', 'TITAN')}!</b> ⚡️\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"🔥 <b>Active Streak:</b> <b>{streak} days in a row</b>\n"
                f"🎯 <b>Today's Focus Targets:</b>\n"
                f"• 🧮 <b>SAT Math</b> — 30 min (Khan Academy & Desmos)\n"
                f"• 📚 <b>IELTS Prep</b> — 30 min (Writing & Speaking)\n"
                f"• 💻 <b>ML & AI Systems</b> — 45 min Deep Work sprint\n"
                f"• 🏃 <b>Sport & Steps</b> — 8,000 steps\n"
                f"• 😴 <b>Healthy Sleep</b> — 8 hours\n\n"
                f"<i>Start your first focus sprint and maintain the fire!</i> 🚀"
            )
        markup = self.formatter.get_habits_inline_keyboard(status_data, webapp_url=self.habits_url, lang=lang)
        return msg, markup

    def send_evening_habit_recap(self, user_id: str) -> Tuple[str, Dict[str, Any]]:
        """Generates evening 21:00 recap alert checking uncompleted targets and protecting streak."""
        user_str = str(user_id)
        lang = self.get_user_language(user_str)
        status_data = self.usage_tracker.get_today_habits_status(user_str)
        completed = status_data.get("completed_count", 0)
        total = status_data.get("total_habits", 0)
        pct = status_data.get("completion_percentage", 0.0)
        streak = status_data.get("gamification", {}).get("streak_current", 0)

        if completed == total and total > 0:
            if lang == "ru":
                msg = (
                    f"🏆 <b>ИДЕАЛЬНЫЙ ДЕНЬ ЗАКРЫТ! (+100 XP БОНУС)</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔥 Стрик защищен и вырос до <b>{streak} дней</b>!\n"
                    f"📖 Не забудь черкнуть пару мыслей или записать голос в <b>/journal</b> перед сном!"
                )
            else:
                msg = (
                    f"🏆 <b>PERFECT DAY ACHIEVED! (+100 XP BONUS)</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"🔥 Streak preserved: <b>{streak} days</b>!\n"
                    f"📖 Record a quick thought or voice note in <b>/journal</b> before sleep!"
                )
        else:
            remaining = total - completed
            if lang == "ru":
                msg = (
                    f"🔔 <b>ВЕЧЕРНИЙ ЧЕКИН ДИСЦИПЛИНЫ (21:00)</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ Осталось закрыть <b>{remaining} задач</b> ({pct}% сделано).\n"
                    f"🔥 <i>Не дай своему стрику сгореть! Отметь сделанное или проведи быстрый блиц-спринт:</i>"
                )
            else:
                msg = (
                    f"🔔 <b>EVENING DISCIPLINE CHECK-IN (21:00)</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ <b>{remaining} targets</b> left today ({pct}% done).\n"
                    f"🔥 <i>Protect your active streak! Mark completed tasks below:</i>"
                )
        markup = self.formatter.get_habits_inline_keyboard(status_data, webapp_url=self.habits_url, lang=lang)
        return msg, markup

    # ==========================================
    # 🧠 ANTI-TILT & DISCIPLINE JOURNAL HANDLERS
    # ==========================================

    def handle_discipline_dashboard(self, user_id: str) -> Tuple[str, Dict[str, Any]]:
        """Handles /discipline or /journal dashboard rendering."""
        user_str = str(user_id)
        lang = self.get_user_language(user_str)
        
        # 1. Fetch raw logs from database
        raw_logs = self.usage_tracker.get_anti_tilt_logs(user_str, limit=50)
        last_tilt = self.usage_tracker.get_user_last_tilt(user_str)

        # 2. Convert to domain entities
        entries = [
            JournalEntry(
                entry_id=log["id"],
                user_id=log["user_id"],
                tag=log["tag"],
                pnl_usd=float(log.get("pnl_usd", 0.0)),
                followed_plan=bool(log.get("followed_plan", 1)),
                notes=log.get("notes", ""),
                timestamp=float(log.get("created_at", time.time()))
            )
            for log in raw_logs
        ]

        # 3. Evaluate discipline summary
        summary = self.anti_tilt_service.evaluate_discipline(
            user_id=user_str,
            entries=entries,
            last_tilt_timestamp=last_tilt
        )

        msg = self.formatter.format_discipline_dashboard(summary, lang=lang)
        markup = self.formatter.get_discipline_journal_keyboard(lang=lang)
        return msg, markup

    def handle_log_tilt(self, user_id: str, tag: str, pnl_usd: float = 0.0, notes: str = "") -> Tuple[str, Dict[str, Any]]:
        """Logs an emotional or plan compliance event."""
        user_str = str(user_id)
        clean_tag = tag.upper().strip()

        prop = self.anti_tilt_service.TAG_PROPERTIES.get(clean_tag, {"name": clean_tag, "score_delta": 0, "is_tilt": False})
        followed_plan = not prop["is_tilt"]

        # Persist log
        self.usage_tracker.record_anti_tilt_log(
            user_id=user_str,
            tag=clean_tag,
            pnl_usd=pnl_usd,
            followed_plan=followed_plan,
            notes=notes
        )

        # If tilt event, trigger tilt cooldown timestamp
        if prop["is_tilt"]:
            self.usage_tracker.set_user_last_tilt(user_str, time.time())

        return self.handle_discipline_dashboard(user_str)

    def handle_tilt_cooldown(self, user_id: str) -> Tuple[str, Dict[str, Any]]:
        """Manually triggers 45m anti-tilt cooling-off period."""
        user_str = str(user_id)
        self.usage_tracker.set_user_last_tilt(user_str, time.time())
        return self.handle_discipline_dashboard(user_str)
