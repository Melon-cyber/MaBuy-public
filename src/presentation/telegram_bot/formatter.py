import os
from typing import Dict, Any

from src.domain.services.risk_plan import RiskPlan


def _assistant_url() -> str:
    """Address of the web assistant (public/index.html)."""
    return os.environ.get("MAINVEST_WEBAPP_URL", "https://mabuy.vercel.app")


def _number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def _price(value: float) -> str:
    return _number(value, 2 if value >= 100 else 4 if value >= 1 else 6)


class TelegramMessageFormatter:
    """Texts (RU/EN) and inline keyboards of the Telegram bot."""

    @staticmethod
    def get_language_selection_markup(lang: str = "ru") -> Dict[str, Any]:
        """Generates initial language selection buttons with back to menu."""
        back_text = "🏠 Главное меню" if lang == "ru" else "🏠 Main Menu"
        return {
            "inline_keyboard": [
                [
                    {"text": "🇷🇺 Русский язык", "callback_data": "set_lang_ru"},
                    {"text": "🇬🇧 English Language", "callback_data": "set_lang_en"}
                ],
                [
                    {"text": back_text, "callback_data": "/start"}
                ]
            ]
        }

    @staticmethod
    def get_inline_keyboard_markup(lang: str = "ru") -> Dict[str, Any]:
        """Main menu."""
        ru = lang == "ru"
        return {
            "inline_keyboard": [
                [{"text": "🧮 Учебный счёт и журнал сделок" if ru else "🧮 Paper account and trade journal", "web_app": {"url": _assistant_url()}}],
                [
                    {"text": "📐 Рассчитать риск" if ru else "📐 Size a trade", "callback_data": "/risk"},
                    {"text": "💵 Депозит" if ru else "💵 Deposit", "callback_data": "/deposit"},
                ],
                [
                    {"text": "📓 Дисциплина" if ru else "📓 Discipline", "callback_data": "/discipline"},
                    {"text": "🎯 Привычки" if ru else "🎯 Habits", "callback_data": "/habit"},
                ],
                [
                    {"text": "📖 Дневник" if ru else "📖 Diary", "callback_data": "/journal"},
                    {"text": "💬 Спросить MaIA" if ru else "💬 Ask MaIA", "callback_data": "/ask"},
                ],
            ]
        }

    @staticmethod
    def get_risk_keyboard(lang: str = "ru") -> Dict[str, Any]:
        ru = lang == "ru"
        return {
            "inline_keyboard": [
                [{"text": "🧮 Открыть полный расчёт" if ru else "🧮 Open the full calculator", "web_app": {"url": _assistant_url()}}],
                [
                    {"text": "💵 Сменить депозит" if ru else "💵 Change deposit", "callback_data": "/deposit"},
                    {"text": "🏠 Главное меню" if ru else "🏠 Main Menu", "callback_data": "/start"},
                ],
            ]
        }

    @staticmethod
    def format_risk_help(deposit: float, lang: str = "ru", failed: bool = False) -> str:
        if lang == "ru":
            return (
                ("⚠️ Не понял числа.\n\n" if failed else "")
                + "📐 <b>Расчёт риска</b>\n"
                "━━━━━━━━━━━━━━━━━━━━━━\n"
                "Напиши цену входа и цену стопа:\n"
                "<code>/risk 60000 58800</code>\n\n"
                "Можно добавить риск в процентах и цель:\n"
                "<code>/risk 60000 58800 0.5 63000</code>\n\n"
                f"Депозит: <b>${_number(deposit)}</b>, риск по умолчанию 1 %.\n"
                "Стоп ниже входа означает лонг, стоп выше входа означает шорт."
            )
        return (
            ("⚠️ I could not read the numbers.\n\n" if failed else "")
            + "📐 <b>Trade size</b>\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            "Send the entry price and the stop price:\n"
            "<code>/risk 60000 58800</code>\n\n"
            "You can add the risk in percent and a target:\n"
            "<code>/risk 60000 58800 0.5 63000</code>\n\n"
            f"Deposit: <b>${_number(deposit)}</b>, default risk 1%.\n"
            "A stop below the entry means long, a stop above the entry means short."
        )

    @staticmethod
    def format_risk_error(reason: str, lang: str = "ru") -> str:
        ru = {
            "not_positive": "Все числа должны быть больше нуля.",
            "risk_too_high": "Риск не может быть больше 100 %.",
            "stop_equals_entry": "Стоп совпадает с ценой входа.",
            "target_on_the_wrong_side": "Цель должна быть по другую сторону от входа, чем стоп.",
            "liquidation_before_stop": "Такая позиция не проходит: биржа ликвидирует её раньше стопа. Уменьши риск.",
        }
        en = {
            "not_positive": "All numbers must be above zero.",
            "risk_too_high": "The risk cannot be above 100%.",
            "stop_equals_entry": "The stop equals the entry price.",
            "target_on_the_wrong_side": "The target must be on the other side of the entry than the stop.",
            "liquidation_before_stop": "This position does not work: the exchange would liquidate it before the stop. Lower the risk.",
        }
        texts, default = (ru, "Не получилось посчитать.") if lang == "ru" else (en, "The calculation failed.")
        return f"⚠️ {texts.get(reason, default)}"

    @staticmethod
    def format_risk_plan(plan: RiskPlan, lang: str = "ru") -> str:
        ru = lang == "ru"
        side = ("Лонг" if ru else "Long") if plan.side == "long" else ("Шорт" if ru else "Short")
        coins = _number(plan.quantity, 6 if plan.quantity < 1 else 3)
        min_leverage = max(1.0, plan.min_leverage)
        if ru:
            lines = [
                f"📐 <b>{side}: вход {_price(plan.entry)}, стоп {_price(plan.stop)}</b>",
                "━━━━━━━━━━━━━━━━━━━━━━",
                f"📦 <b>Размер:</b> <code>{coins}</code> монет, это ${_number(plan.notional)}",
                f"🛑 <b>Убыток на стопе:</b> ${_number(plan.loss)} ({plan.risk_percent:g} % от ${_number(plan.deposit)}), "
                f"из них комиссии и проскальзывание ${_number(plan.costs)}",
                f"⚖️ <b>Безубыток:</b> {_price(plan.break_even)}",
                f"🔧 <b>Плечо:</b> от {_number(min_leverage, 1)}x до {plan.max_leverage}x. Выше биржа может закрыть позицию раньше стопа",
            ]
            if plan.profit is not None:
                lines.append(f"🎯 <b>На цели {_price(plan.target)}:</b> ${_number(plan.profit)}, это {_number(plan.ratio, 2)} риска")
            if plan.required_win_rate is not None:
                lines.append(f"📊 Чтобы выйти в ноль, нужно не меньше {plan.required_win_rate * 100:.0f} % таких сделок в плюс")
            if "target_too_close" in plan.warnings:
                lines.append("⚠️ Цель слишком близко: расходы съедят всю прибыль.")
            if "high_risk" in plan.warnings:
                left = 100 * (1 - plan.risk_percent / 100) ** 10
                lines.append(f"⚠️ При таком риске 10 убытков подряд оставят {left:.0f} % депозита.")
            if "high_costs" in plan.warnings:
                lines.append(f"⚠️ Расходы составляют {100 * plan.costs / plan.loss:.0f} % риска: стоп очень близко ко входу.")
            lines.append("\n<i>Комиссия 0,05 % и проскальзывание 0,03 % за сторону, funding не учтён. Это расчёт, а не совет войти.</i>")
        else:
            lines = [
                f"📐 <b>{side}: entry {_price(plan.entry)}, stop {_price(plan.stop)}</b>",
                "━━━━━━━━━━━━━━━━━━━━━━",
                f"📦 <b>Size:</b> <code>{coins}</code> coins, worth ${_number(plan.notional)}",
                f"🛑 <b>Loss at the stop:</b> ${_number(plan.loss)} ({plan.risk_percent:g}% of ${_number(plan.deposit)}), "
                f"including fees and slippage of ${_number(plan.costs)}",
                f"⚖️ <b>Break-even:</b> {_price(plan.break_even)}",
                f"🔧 <b>Leverage:</b> from {_number(min_leverage, 1)}x to {plan.max_leverage}x. Above that the exchange may close the position before the stop",
            ]
            if plan.profit is not None:
                lines.append(f"🎯 <b>At the target {_price(plan.target)}:</b> ${_number(plan.profit)}, {_number(plan.ratio, 2)} times the risk")
            if plan.required_win_rate is not None:
                lines.append(f"📊 To break even, at least {plan.required_win_rate * 100:.0f}% of such trades must win")
            if "target_too_close" in plan.warnings:
                lines.append("⚠️ The target is too close: costs eat the whole profit.")
            if "high_risk" in plan.warnings:
                left = 100 * (1 - plan.risk_percent / 100) ** 10
                lines.append(f"⚠️ At this risk 10 losses in a row leave {left:.0f}% of the deposit.")
            if "high_costs" in plan.warnings:
                lines.append(f"⚠️ Costs are {100 * plan.costs / plan.loss:.0f}% of the risk: the stop is very close to the entry.")
            lines.append("\n<i>Fee 0.05% and slippage 0.03% per side, funding not included. This is arithmetic, not advice to enter.</i>")
        return "\n".join(lines)

    @staticmethod
    def format_deposit_menu(current_deposit: float, lang: str = "ru") -> str:
        if lang == "ru":
            return (
                "💵 <b>Депозит для расчётов</b>\n"
                "━━━━━━━━━━━━━━━━━━━━━━\n"
                f"Сейчас: <b>${_number(current_deposit)}</b>\n\n"
                "От него считается размер позиции в /risk. Выбери сумму кнопкой или напиши свою:\n"
                "<code>/deposit 2500</code>"
            )
        return (
            "💵 <b>Deposit for calculations</b>\n"
            "━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Now: <b>${_number(current_deposit)}</b>\n\n"
            "The /risk command sizes positions from it. Pick a sum below or send your own:\n"
            "<code>/deposit 2500</code>"
        )

    @staticmethod
    def get_deposit_keyboard(current_deposit: float, lang: str = "ru") -> Dict[str, Any]:
        """Generates interactive quick buttons for deposit management."""
        c = int(round(current_deposit))
        if lang == "ru":
            return {
                "inline_keyboard": [
                    [
                        {"text": f"{'✅ ' if c==100 else ''}$100", "callback_data": "set_dep_100"},
                        {"text": f"{'✅ ' if c==500 else ''}$500", "callback_data": "set_dep_500"},
                        {"text": f"{'✅ ' if c==1000 else ''}$1,000", "callback_data": "set_dep_1000"}
                    ],
                    [
                        {"text": f"{'✅ ' if c==2500 else ''}$2,500", "callback_data": "set_dep_2500"},
                        {"text": f"{'✅ ' if c==5000 else ''}$5,000", "callback_data": "set_dep_5000"},
                        {"text": f"{'✅ ' if c==10000 else ''}$10,000", "callback_data": "set_dep_10000"}
                    ],
                    [
                        {"text": "🏠 Главное меню", "callback_data": "/start"}
                    ]
                ]
            }
        else:
            return {
                "inline_keyboard": [
                    [
                        {"text": f"{'✅ ' if c==100 else ''}$100", "callback_data": "set_dep_100"},
                        {"text": f"{'✅ ' if c==500 else ''}$500", "callback_data": "set_dep_500"},
                        {"text": f"{'✅ ' if c==1000 else ''}$1,000", "callback_data": "set_dep_1000"}
                    ],
                    [
                        {"text": f"{'✅ ' if c==2500 else ''}$2,500", "callback_data": "set_dep_2500"},
                        {"text": f"{'✅ ' if c==5000 else ''}$5,000", "callback_data": "set_dep_5000"},
                        {"text": f"{'✅ ' if c==10000 else ''}$10,000", "callback_data": "set_dep_10000"}
                    ],
                    [
                        {"text": "🏠 Main Menu", "callback_data": "/start"}
                    ]
                ]
            }

    @staticmethod
    def format_habits_overview(status_data: Dict[str, Any], lang: str = "ru") -> str:
        """Formats the Daily Habits & Focus Sprint summary message for Telegram."""
        date_str = status_data.get("date", "")
        total = status_data.get("total_habits", 0)
        completed = status_data.get("completed_count", 0)
        pct = status_data.get("completion_percentage", 0.0)
        habits = status_data.get("habits", [])
        gam = status_data.get("gamification", {})
        rank = gam.get("rank", {})
        
        rank_title = rank.get("title", "NPC")
        rank_icon = rank.get("icon", "🥔")
        current_xp = gam.get("xp", 0)
        next_xp = rank.get("next_rank_xp", 300)
        streak = gam.get("streak_current", 0)

        # Progress bar
        blocks_done = max(0, min(10, int(round(pct / 10))))
        bar = "█" * blocks_done + "░" * (10 - blocks_done)

        ru_quotes = [
            "⚡️ <i>«Боль дисциплины длится секунды. Боль сожаления — всю жизнь.»</i> — David Goggins",
            "⚡️ <i>«Работай так усердно, будто на твое место претендуют 100 лучших умов.»</i> — Elon Musk",
            "⚡️ <i>«Твой соперник — вчерашний ты. Решай на 1 задачу больше, пиши чище.»</i> — Kobe Bryant",
            "⚡️ <i>«45 минут чистого фокуса ценнее 8 часов иллюзии работы.»</i> — Cal Newport",
            "⚡️ <i>«Каждый решенный тест SAT приближает тебя к офферу мечты в NU.»</i> — Academic Mindset",
            "⚡️ <i>«Дисциплина сажает за стол, пока остальные ищут оправдания.»</i> — Marcus Aurelius",
            "⚡️ <i>«100 формул, 100 строк кода, 100 отжиманий. Секрет — в непрерывности.»</i> — Saitama Mindset",
            "⚡️ <i>«Твой мозг — это нейросеть. Обучай его на лучших датасетах: формулах и коде.»</i> — Andrej Karpathy"
        ]
        import random
        daily_quote = random.choice(ru_quotes)

        lines = []
        if lang == "ru":
            lines.append(f"🎯 <b>ТРЕКЕР ПРИВЫЧЕК & ФОКУС-СПРИНТ</b>")
            lines.append(f"━━━━━━━━━━━━━━━━━━━━━━")
            lines.append(f"👑 <b>Ранг:</b> {rank_icon} <b>{rank_title}</b> ({current_xp}/{next_xp} XP)")
            lines.append(f"🔥 <b>Стрик активности:</b> <b>{streak} дн. подряд</b>")
            lines.append(f"📊 <b>Прогресс сегодня:</b> <code>[{bar}]</code> <b>{pct}%</b> ({completed}/{total})")
            lines.append("")
            lines.append(daily_quote)
            lines.append("")
            lines.append(f"📋 <b>Чек-лист на сегодня ({date_str}):</b>")
            
            for h in habits:
                check_sym = "✅" if h.get("is_completed") else "⬜️"
                dl = f" (⏰ {h.get('deadline_time')})" if h.get('deadline_time') else ""
                lines.append(f"{check_sym} {h.get('icon', '🎯')} <b>{h.get('title')}</b>{dl}")
            
            lines.append("")
            if completed == total and total > 0:
                lines.append(f"🏆 <i>Идеальный день закрыт! 1% лучших. +100 XP бонус зачислен!</i> 🔥")
            else:
                lines.append(f"💡 <i>Отметьте задачи кнопками ниже:</i>")
        else:
            lines.append(f"🎯 <b>HABIT TRACKER & FOCUS VAULT</b>")
            lines.append(f"━━━━━━━━━━━━━━━━━━━━━━")
            lines.append(f"👑 <b>Rank:</b> {rank_icon} <b>{rank_title}</b> ({current_xp}/{next_xp} XP)")
            lines.append(f"🔥 <b>Active Streak:</b> <b>{streak} days</b>")
            lines.append(f"📊 <b>Daily Progress:</b> <code>[{bar}]</code> <b>{pct}%</b> ({completed}/{total})")
            lines.append("")
            lines.append(f"⚡️ <i>«Discipline is the bridge between goals and accomplishment.»</i>")
            lines.append("")
            lines.append(f"📋 <b>Today's Targets ({date_str}):</b>")
            for h in habits:
                check_sym = "✅" if h.get("is_completed") else "⬜️"
                dl = f" (⏰ {h.get('deadline_time')})" if h.get('deadline_time') else ""
                lines.append(f"{check_sym} {h.get('icon', '🎯')} <b>{h.get('title')}</b>{dl}")
            lines.append("")
            if completed == total and total > 0:
                lines.append(f"🏆 <i>Perfect day! Top 1% achieved. +100 XP bonus awarded!</i> 🔥")
            else:
                lines.append(f"💡 <i>Check off tasks below:</i>")

        return "\n".join(lines)

    @staticmethod
    def get_habits_inline_keyboard(status_data: Dict[str, Any], webapp_url: str = "", lang: str = "ru") -> Dict[str, Any]:
        """Generates inline keyboard for habit check-ins and WebApp launch."""
        habits = status_data.get("habits", [])
        rows = []

        # Habit quick check buttons
        for h in habits:
            status_ico = "✅" if h.get("is_completed") else "⬜️"
            btn_text = f"{status_ico} {h.get('icon', '')} {h.get('title')[:22]}"
            rows.append([
                {"text": btn_text, "callback_data": f"/habit_toggle {h.get('habit_id')}"}
            ])

        # Bottom row: Open WebApp & Actions
        if lang == "ru":
            if webapp_url:
                rows.append([{"text": "📱 Открыть WebApp Трекер & Дневник", "web_app": {"url": webapp_url}}])
            rows.append([
                {"text": "📊 Статистика & AI Аналитика", "callback_data": "stats_period_week"},
                {"text": "⚡️ 45м Спринт", "callback_data": "/habit_sprint"}
            ])
            rows.append([
                {"text": "📖 Дневник Памяти", "callback_data": "/journal"},
                {"text": "🔄 Обновить", "callback_data": "/habit"}
            ])
        else:
            if webapp_url:
                rows.append([{"text": "📱 Open WebApp Tracker & Vault", "web_app": {"url": webapp_url}}])
            rows.append([
                {"text": "📊 AI Habits & Analytics", "callback_data": "stats_period_week"},
                {"text": "⚡️ 45m Sprint", "callback_data": "/habit_sprint"}
            ])
            rows.append([
                {"text": "📖 Memory Vault", "callback_data": "/journal"},
                {"text": "🔄 Refresh", "callback_data": "/habit"}
            ])

        return {"inline_keyboard": rows}

    @staticmethod
    def format_habit_statistics(stats_data: Dict[str, Any], period: str = "week", lang: str = "ru") -> str:
        """Formats comprehensive quantitative statistics & AI coaching card for Telegram."""
        period_clean = period.lower().strip()
        days = stats_data.get("days", 7)
        comp_rate = stats_data.get("completion_rate", 0.0)
        consistency = stats_data.get("consistency_score", 0.0)
        done_tasks = stats_data.get("total_completed_tasks", 0)
        possible_tasks = stats_data.get("total_possible_tasks", 0)
        total_hours = stats_data.get("total_hours_logged", 0.0)
        active_days = stats_data.get("total_active_days", 0)
        streak = stats_data.get("streak_current", 0)
        streak_best = stats_data.get("streak_best", 0)
        rank = stats_data.get("rank", {})
        ai_coach = stats_data.get("ai_coach", {})
        cats = stats_data.get("category_breakdown", {})

        # Visual progress bars
        comp_blocks = max(0, min(10, int(round(comp_rate / 10))))
        comp_bar = "█" * comp_blocks + "░" * (10 - comp_blocks)

        period_title_ru = {
            "week": "⚡️ НЕДЕЛЬНЫЙ СПРИНТ (7 ДНЕЙ)",
            "month": "🗓 МЕСЯЧНЫЙ ОБЗОР (30 ДНЕЙ)",
            "year": "🏆 ГОДОВАЯ МАКРО-АНАЛИТИКА (365 ДНЕЙ)"
        }.get(period_clean, "📊 СТАТИСТИКА ПРИВЫЧЕК")

        period_title_en = {
            "week": "⚡️ WEEKLY TACTICAL SPRINT (7 DAYS)",
            "month": "🗓 MONTHLY OVERVIEW (30 DAYS)",
            "year": "🏆 ANNUAL MASTERY REVIEW (365 DAYS)"
        }.get(period_clean, "📊 HABIT STATISTICS")

        lines = []
        if lang == "ru":
            lines.append(f"📊 <b>{period_title_ru}</b>")
            lines.append(f"━━━━━━━━━━━━━━━━━━━━━━")
            lines.append(f"👑 <b>Ранг & Уровень:</b> {rank.get('icon', '🥔')} <b>{rank.get('title', 'NPC')}</b> (Стрик: <b>{streak} дн.</b> | Рекорд: {streak_best})")
            lines.append(f"📈 <b>Дисциплина выполнения:</b> <code>[{comp_bar}]</code> <b>{comp_rate}%</b>")
            lines.append(f"🔥 <b>Активных дней:</b> <b>{active_days} из {days}</b> (Стабильность: <code>{consistency:.0f}%</code>)")
            lines.append(f"⏱ <b>Время чистого фокуса:</b> <b>{total_hours} часов</b> ({done_tasks}/{possible_tasks} задач)")
            lines.append("")
            lines.append(f"🧮 <b>РАСПРЕДЕЛЕНИЕ НАГРУЗКИ ПО КАТЕГОРИЯМ:</b>")
            
            for k, cat in cats.items():
                c_done = cat.get("completed", 0)
                c_hrs = round(cat.get("minutes", 0) / 60.0, 1)
                lines.append(f" • {cat.get('icon', '🎯')} <b>{cat.get('title')}:</b> {c_done} задач (<code>{c_hrs} ч</code>)")
            
            lines.append("")
            lines.append(f"🧠 <b>ВЕРДИКТ ИИ-КОУЧА ({ai_coach.get('grade', 'A')}):</b>")
            lines.append(f"<i>{ai_coach.get('momentum', '⚡️ Высокий темп')}</i>")
            lines.append(f"💡 <i>«{ai_coach.get('recommendation', '')}»</i>")
            lines.append("━━━━━━━━━━━━━━━━━━━━━━")
            lines.append("<i>Переключайте периоды кнопками ниже:</i>")
        else:
            lines.append(f"📊 <b>{period_title_en}</b>")
            lines.append(f"━━━━━━━━━━━━━━━━━━━━━━")
            lines.append(f"👑 <b>Rank:</b> {rank.get('icon', '🥔')} <b>{rank.get('title', 'NPC')}</b> (Streak: <b>{streak}d</b> | Best: {streak_best})")
            lines.append(f"📈 <b>Completion Rate:</b> <code>[{comp_bar}]</code> <b>{comp_rate}%</b>")
            lines.append(f"🔥 <b>Consistency:</b> <b>{active_days}/{days} active days</b> (<code>{consistency:.0f}%</code>)")
            lines.append(f"⏱ <b>Deep Work Invested:</b> <b>{total_hours} hours</b> ({done_tasks}/{possible_tasks} tasks)")
            lines.append("")
            lines.append(f"🧮 <b>CATEGORY BREAKDOWN:</b>")
            for k, cat in cats.items():
                c_done = cat.get("completed", 0)
                c_hrs = round(cat.get("minutes", 0) / 60.0, 1)
                lines.append(f" • {cat.get('icon', '🎯')} <b>{cat.get('title')}:</b> {c_done} tasks (<code>{c_hrs}h</code>)")
            lines.append("")
            lines.append(f"🧠 <b>AI COACH VERDICT ({ai_coach.get('grade', 'A')}):</b>")
            lines.append(f"<i>{ai_coach.get('momentum', '⚡️ High Momentum')}</i>")
            lines.append(f"💡 <i>«{ai_coach.get('recommendation', '')}»</i>")
            lines.append("━━━━━━━━━━━━━━━━━━━━━━")
            lines.append("<i>Toggle period below:</i>")

        return "\n".join(lines)

    @staticmethod
    def get_habit_stats_keyboard(period: str = "week", webapp_url: str = "", lang: str = "ru") -> Dict[str, Any]:
        """Buttons for switching between the week, month and year statistics of habits."""
        ru = lang == "ru"
        names = {
            "week": "📅 7 Дней" if ru else "📅 7 Days",
            "month": "🗓 30 Дней" if ru else "🗓 30 Days",
            "year": "🏆 1 Год" if ru else "🏆 1 Year",
        }
        current = period.lower().strip()
        last_row = [{"text": "🎯 К привычкам" if ru else "🎯 To Habits", "callback_data": "/habit"}]
        if webapp_url:
            last_row.insert(0, {"text": "📱 WebApp Аналитика & Графики" if ru else "📱 WebApp Analytics & Charts", "web_app": {"url": webapp_url}})
        return {
            "inline_keyboard": [
                [{"text": ("🔘 " if key == current else "") + name, "callback_data": f"stats_period_{key}"} for key, name in names.items()],
                last_row,
            ]
        }

    @staticmethod
    def format_voice_saved_card(track_info: Dict[str, Any], total_tracks: int, lang: str = "ru") -> str:
        """Formats feedback card when a new voice note or audio is saved/appended."""
        duration = int(track_info.get("duration", 0))
        label = track_info.get("label", "Голосовая заметка")
        
        mins = duration // 60
        secs = duration % 60
        dur_str = f"{mins}м {secs}с" if mins > 0 else f"{secs} сек"

        if lang == "ru":
            return (
                f"🎙️ <b>ГОЛОСОВАЯ ЗАМЕТКА ДОБАВЛЕНА В ДНЕВНИК!</b> (+50 XP) ⚡️\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📝 <b>Запись:</b> {label}\n"
                f"⏱ <b>Длительность:</b> <code>{dur_str}</code>\n"
                f"📂 <b>Всего аудиозаметок за сегодня:</b> <b>{total_tracks}</b>\n\n"
                f"🔒 <i>Запись сохранена в ваш приватный альбом. Вы можете прослушать её или дозаписать еще голосовые мысли в любое время!</i>"
            )
        else:
            return (
                f"🎙️ <b>VOICE NOTE SAVED TO MEMORY VAULT!</b> (+50 XP) ⚡️\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"📝 <b>Track:</b> {label}\n"
                f"⏱ <b>Duration:</b> <code>{dur_str}</code>\n"
                f"📂 <b>Total Voice Notes Today:</b> <b>{total_tracks}</b>\n\n"
                f"🔒 <i>Saved to your private vault. Listen or record additional voice thoughts anytime!</i>"
            )

    # ==========================================
    # 🧠 ANTI-TILT & DISCIPLINE JOURNAL (PSYCHOLOGY)
    # ==========================================

    @staticmethod
    def format_discipline_dashboard(summary: Any, lang: str = "ru") -> str:
        """Formats the trader's personal discipline dashboard and score."""
        score = summary.discipline_score
        grade = summary.grade
        streak = summary.clean_streak_days
        total_logs = summary.total_journal_entries
        fomo = summary.fomo_count
        revenge = summary.revenge_count
        compliance = summary.plan_compliance_pct
        advice = summary.stoic_advice

        score_fill = max(1, min(10, score // 10))
        score_bar = "🟢" * (score_fill // 2) + "⚪️" * (5 - (score_fill // 2))

        if lang == "ru":
            cooldown_block = ""
            if summary.is_in_tilt_cooldown:
                mins = int(summary.cooldown_remaining_sec // 60)
                secs = int(summary.cooldown_remaining_sec % 60)
                cooldown_block = (
                    f"🛑 <b>РЕЖИМ АНТИ-ТИЛЬТ ТАЙМАУТА АКТИВЕН:</b>\n"
                    f"• Остыньте от графика. До разблокировки: <b>{mins}м {secs}с</b>\n\n"
                )

            return (
                f"🧠 <b>ДНЕВНИК ДИСЦИПЛИНЫ И ПСИХОЛОГИИ ТРЕЙДЕРА</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"🏆 <b>Ранг Дисциплины:</b> {grade}\n"
                f"📊 <b>Discipline Score:</b> [{score_bar}] <b>{score} / 100</b>\n"
                f"🔥 <b>Серия без нарушений риска:</b> <b>{streak} дн.</b>\n"
                f"📐 <b>Исполнение торгового плана:</b> <b>{compliance:.1f}%</b>\n\n"
                f"{cooldown_block}"
                f"📋 <b>СТАТИСТИКА ОШИБОК:</b>\n"
                f"• Входы без плана (FOMO): <b>{fomo}</b>\n"
                f"• Попытки отыграться (Revenge): <b>{revenge}</b>\n"
                f"• Всего записей в журнале: <b>{total_logs}</b>\n\n"
                f"🧘 <b>ЦИТАТА ДНЯ:</b>\n"
                f"<i>«{advice}»</i>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 <i>Отметьте исход последней сделки кнопками ниже:</i>"
            )
        else:
            cooldown_block = ""
            if summary.is_in_tilt_cooldown:
                mins = int(summary.cooldown_remaining_sec // 60)
                secs = int(summary.cooldown_remaining_sec % 60)
                cooldown_block = (
                    f"🛑 <b>ANTI-TILT COOLDOWN ACTIVE:</b>\n"
                    f"• Step away from charts. Unlocks in: <b>{mins}m {secs}s</b>\n\n"
                )

            return (
                f"🧠 <b>TRADER DISCIPLINE & PSYCHOLOGY JOURNAL</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"🏆 <b>Discipline Rank:</b> {grade}\n"
                f"📊 <b>Discipline Score:</b> [{score_bar}] <b>{score} / 100</b>\n"
                f"🔥 <b>Zero-Tilt Streak:</b> <b>{streak} days</b>\n"
                f"📐 <b>Trade Plan Compliance:</b> <b>{compliance:.1f}%</b>\n\n"
                f"{cooldown_block}"
                f"📋 <b>PSYCHOLOGY AUDIT:</b>\n"
                f"• FOMO Entries: <b>{fomo}</b>\n"
                f"• Revenge Trades: <b>{revenge}</b>\n"
                f"• Total Logged Entries: <b>{total_logs}</b>\n\n"
                f"🧘 <b>STOIC ADVICE:</b>\n"
                f"<i>«{advice}»</i>\n"
                f"━━━━━━━━━━━━━━━━━━━━━━\n"
                f"💡 <i>Log your latest trade reflection below:</i>"
            )

    @staticmethod
    def get_discipline_journal_keyboard(lang: str = "ru") -> Dict[str, Any]:
        """Generates interactive buttons for Logging Trade Psychology & Self-Reflection."""
        if lang == "ru":
            return {
                "inline_keyboard": [
                    [
                        {"text": "✅ Исполнил план на 100% (+5)", "callback_data": "/log_tilt FOLLOWED_PLAN"}
                    ],
                    [
                        {"text": "⏳ Ранний выход из страха (-5)", "callback_data": "/log_tilt EARLY_EXIT"},
                        {"text": "⚠️ Вход без плана, FOMO (-15)", "callback_data": "/log_tilt FOMO_ENTRY"}
                    ],
                    [
                        {"text": "🚨 Превысил плечо/риск (-20)", "callback_data": "/log_tilt OVERLEVERAGED"},
                        {"text": "🔥 Отыгрыш / Revenge (-25)", "callback_data": "/log_tilt REVENGE_TRADE"}
                    ],
                    [
                        {"text": "🧘 45м Анти-Тильт Таймаут", "callback_data": "/tilt_cooldown"},
                        {"text": "🔄 Обновить Дневник", "callback_data": "/discipline"}
                    ]
                ]
            }
        else:
            return {
                "inline_keyboard": [
                    [
                        {"text": "✅ Followed Plan 100% (+5)", "callback_data": "/log_tilt FOLLOWED_PLAN"}
                    ],
                    [
                        {"text": "⏳ Fearful Early Exit (-5)", "callback_data": "/log_tilt EARLY_EXIT"},
                        {"text": "⚠️ FOMO Entry (-15)", "callback_data": "/log_tilt FOMO_ENTRY"}
                    ],
                    [
                        {"text": "🚨 Overleveraged (-20)", "callback_data": "/log_tilt OVERLEVERAGED"},
                        {"text": "🔥 Revenge Trade (-25)", "callback_data": "/log_tilt REVENGE_TRADE"}
                    ],
                    [
                        {"text": "🧘 45m Anti-Tilt Cooldown", "callback_data": "/tilt_cooldown"},
                        {"text": "🔄 Refresh Journal", "callback_data": "/discipline"}
                    ]
                ]
            }
