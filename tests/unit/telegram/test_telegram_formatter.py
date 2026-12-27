"""Bot service: risk calculator, deposit, menu. The bot must not speak of forecasts, signals or tariffs."""

import json
import re

import pytest

from src.infrastructure.persistence.sqlite_tracker import SQLiteTracker
from src.presentation.telegram_bot.bot import MaBuyTelegramBot
from src.presentation.telegram_bot.formatter import TelegramMessageFormatter

USER = "555"


@pytest.fixture
def bot(tmp_path):
    service = MaBuyTelegramBot()
    service.usage_tracker = SQLiteTracker(db_path=str(tmp_path / "bot.db"))
    return service


def test_risk_card_uses_the_saved_deposit(bot):
    bot.handle_deposit(USER, "2000")
    text, _ = bot.handle_calc_risk(USER, "100 95 1 110")
    assert "20.00" in text.replace(",", ".")  # 1 % of 2000
    assert "лонг" in text.lower() or "long" in text.lower()


def test_risk_accepts_a_decimal_comma_and_a_short(bot):
    text, _ = bot.handle_calc_risk(USER, "60000,5 61000 0,5%")
    assert "шорт" in text.lower() or "short" in text.lower()


@pytest.mark.parametrize("args", ["", "100", "abc def", "100 95 1 110 5"])
def test_risk_explains_the_format_when_numbers_are_missing(bot, args):
    text, _ = bot.handle_calc_risk(USER, args)
    assert "/risk" in text


@pytest.mark.parametrize("args", ["100 100", "0 95", "100 95 101", "100 95 1 90", "100 99.99 100", "nan 95"])
def test_impossible_trade_gets_a_reason_not_a_size(bot, args):
    text, _ = bot.handle_calc_risk(USER, args)
    assert text != bot.handle_calc_risk(USER, "100 95")[0]
    assert not re.search(r"not_positive|too_high|equals_entry|wrong_side|before_stop", text)


@pytest.mark.parametrize("amount, saved", [("1500", 1500.0), ("$250", 250.0), ("99,5", 99.5)])
def test_deposit_is_saved(bot, amount, saved):
    bot.handle_deposit(USER, amount)
    assert bot.usage_tracker.get_user_deposit(USER) == saved


@pytest.mark.parametrize("amount", ["nan", "inf", "-5", "0", "много"])
def test_bad_deposit_is_not_saved(bot, amount):
    bot.handle_deposit(USER, "700")
    bot.handle_deposit(USER, amount)
    assert bot.usage_tracker.get_user_deposit(USER) == 700


@pytest.mark.parametrize("lang", ["ru", "en"])
def test_menu_and_help_offer_nothing_that_was_removed(bot, lang):
    bot.set_user_language(USER, lang)
    shown = " ".join([
        bot.handle_start(USER), bot.handle_help(USER), bot.handle_calc_risk(USER)[0], bot.handle_deposit(USER)[0],
        json.dumps(TelegramMessageFormatter.get_inline_keyboard_markup(lang=lang), ensure_ascii=False),
    ]).lower()
    for word in ("/predict", "/subscribe", "/autotrade", "/alerts", "pari17", "vip", "winrate", "leaderboard"):
        assert word not in shown
