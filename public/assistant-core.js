/* Расчёты помощника MaBuy. Без сети и без DOM, поэтому их можно проверять тестами. */
(function () {
  "use strict";

  const MINUTE = 60000;
  const HOUR = 60 * MINUTE;

  // Приблизительная доля поддерживающей маржи для небольших позиций Binance USD-M.
  const MAINTENANCE = { BTCUSDT: 0.005, ETHUSDT: 0.005, SOLUSDT: 0.01 };

  function sideSign(side) {
    if (side === "long") return 1;
    if (side === "short") return -1;
    throw new Error("Неизвестное направление");
  }

  const isPrice = (value) => Number.isFinite(value) && value > 0;

  /** Цена исполнения рыночного ордера: проскальзывание всегда против нас. */
  function fill(price, sign, action, slippage) {
    return price * (1 + (action === "open" ? sign : -sign) * slippage);
  }

  function floorToStep(quantity, step) {
    if (!step) return quantity;
    const digits = Math.max(0, Math.round(-Math.log10(step)));
    return Number((Math.floor(quantity / step + 1e-9) * step).toFixed(digits));
  }

  /** Чистый результат сделки: движение цены минус комиссии минус funding. */
  function tradeResult({ side, quantity, entryFill, exitFill, fee, funding = 0 }) {
    const gross = sideSign(side) * quantity * (exitFill - entryFill);
    const fees = quantity * fee * (entryFill + exitFill);
    return { gross, fees, funding, net: gross - fees - funding };
  }

  function liquidationPrice(side, entry, leverage, maintenance) {
    return entry * (1 - sideSign(side) * (1 / leverage - maintenance));
  }

  /**
   * План сделки. Размер подбирается так, чтобы стоп вместе с комиссиями
   * и проскальзыванием стоил не больше выбранного риска.
   */
  function plan(input) {
    const { deposit, riskPercent, side, entry, stop, target, leverage, fee, slippage, symbol, rules } = input;
    const errors = [];
    const warnings = [];
    const sign = sideSign(side);
    if (!isPrice(deposit)) errors.push("Укажи депозит больше нуля.");
    if (!(riskPercent > 0 && riskPercent <= 100)) errors.push("Риск должен быть от 0 до 100 %.");
    if (!isPrice(entry)) errors.push("Нет цены входа.");
    if (!isPrice(stop)) errors.push("Укажи цену стопа.");
    if (!(leverage >= 1 && leverage <= 125)) errors.push("Плечо должно быть от 1 до 125.");
    if (!errors.length && sign * (entry - stop) <= 0) {
      errors.push(side === "long" ? "Для лонга стоп должен быть ниже входа." : "Для шорта стоп должен быть выше входа.");
    }
    const hasTarget = target !== null && target !== undefined;
    if (hasTarget && !isPrice(target)) errors.push("Цель должна быть больше нуля.");
    else if (hasTarget && !errors.length && sign * (target - entry) <= 0) {
      errors.push(side === "long" ? "Для лонга цель должна быть выше входа." : "Для шорта цель должна быть ниже входа.");
    }
    if (errors.length) return { ok: false, errors, warnings };

    const entryFill = fill(entry, sign, "open", slippage);
    const stopFill = fill(stop, sign, "close", slippage);
    const lossPerUnit = -tradeResult({ side, quantity: 1, entryFill, exitFill: stopFill, fee }).net;
    const riskAmount = deposit * riskPercent / 100;
    const quantity = floorToStep(riskAmount / lossPerUnit, rules && rules.step);
    const notional = quantity * entryFill;
    if (!(quantity > 0) || (rules && rules.minNotional && notional < rules.minNotional)) {
      errors.push("Позиция меньше минимума Binance. Нужен больший депозит, больший риск или более близкий стоп.");
    }
    const margin = notional / leverage;
    if (margin > deposit) {
      errors.push(`Не хватает депозита на залог. Нужно плечо не меньше ${Math.ceil(notional / deposit * 10) / 10}x или более далёкий стоп.`);
    }
    const liquidation = leverage > 1 || side === "short"
      ? liquidationPrice(side, entryFill, leverage, MAINTENANCE[symbol] || 0.01) : null;
    if (liquidation !== null && sign * (stop - liquidation) <= 0) {
      errors.push("Ликвидация наступит раньше стопа. Снизь плечо или поставь стоп ближе.");
    }
    if (errors.length) return { ok: false, errors, warnings };

    const atStop = tradeResult({ side, quantity, entryFill, exitFill: stopFill, fee });
    const loss = -atStop.net;
    const costs = loss - quantity * Math.abs(entry - stop);
    const breakEven = sign > 0
      ? entryFill * (1 + fee) / ((1 - fee) * (1 - slippage))
      : entryFill * (1 - fee) / ((1 + fee) * (1 + slippage));
    let profit = null;
    let ratio = null;
    let requiredWinRate = null;
    if (hasTarget) {
      profit = tradeResult({ side, quantity, entryFill, exitFill: target, fee }).net;
      ratio = profit / loss;
      if (profit <= 0) warnings.push("Цель слишком близко: комиссии и проскальзывание съедят всю прибыль.");
      else requiredWinRate = 1 / (1 + ratio);
    }
    if (riskPercent > 2) warnings.push(`Риск ${riskPercent} % на сделку: 10 убытков подряд оставят ${(100 * (1 - riskPercent / 100) ** 10).toFixed(0)} % депозита.`);
    if (costs / loss > 0.25) warnings.push(`Расходы составляют ${(100 * costs / loss).toFixed(0)} % риска: стоп очень близко ко входу.`);
    return {
      ok: true, errors, warnings, quantity, notional, margin, loss, costs, breakEven, profit, ratio,
      requiredWinRate, liquidation, entryFill, stopFill, minLeverage: notional / deposit,
    };
  }

  /**
   * Сработал ли стоп или цель внутри свечи. Если свеча задела обе цены,
   * порядок неизвестен и засчитывается стоп.
   */
  function candleExit(position, candle) {
    const sign = sideSign(position.side);
    const worst = sign > 0 ? candle.low : candle.high;
    const best = sign > 0 ? candle.high : candle.low;
    const hitStop = sign * (worst - position.stop) <= 0;
    const hitTarget = position.target !== null && sign * (best - position.target) >= 0;
    if (hitStop) {
      const gapped = sign * (candle.open - position.stop) <= 0;
      return { reason: "stop", price: gapped ? candle.open : position.stop, ambiguous: hitTarget && !gapped };
    }
    if (hitTarget) return { reason: "target", price: position.target, ambiguous: false };
    return null;
  }

  /** Проверка по текущим ценам: лонг закрывается по bid, шорт по ask. */
  function quoteExit(position, quote) {
    const sign = sideSign(position.side);
    const price = sign > 0 ? quote.bid : quote.ask;
    if (sign * (price - position.stop) <= 0) return { reason: "stop", price, ambiguous: false };
    if (position.target !== null && sign * (price - position.target) >= 0) {
      return { reason: "target", price: position.target, ambiguous: false };
    }
    return null;
  }

  /** Какие свечи запросить, чтобы покрыть [from, to): минутные, а для долгого перерыва часовые в середине. */
  function candleSegments(from, to) {
    from = Math.ceil(from / MINUTE) * MINUTE;
    to = Math.floor(to / MINUTE) * MINUTE;
    if (to <= from) return [];
    const hourStart = Math.ceil(from / HOUR) * HOUR;
    const hourEnd = Math.floor(to / HOUR) * HOUR;
    if (to - from <= 3 * 24 * HOUR || hourEnd <= hourStart) return [{ interval: "1m", from, to }];
    return [
      { interval: "1m", from, to: hourStart },
      { interval: "1h", from: hourStart, to: hourEnd },
      { interval: "1m", from: hourEnd, to },
    ].filter((segment) => segment.to > segment.from);
  }

  /** Funding за расчёты в (openedAt, closedAt]. Положительная ставка: платит лонг. */
  function fundingCost(position, rates, closedAt) {
    return rates
      .filter((rate) => rate.time > position.openedAt && rate.time <= closedAt)
      .reduce((sum, rate) => sum + sideSign(position.side) * position.quantity * rate.price * rate.rate, 0);
  }

  function closeTrade(position, exit, closedAt, funding, costs) {
    // Стоп и ручное закрытие исполняются рыночным ордером, цель лимитным.
    const exitFill = exit.reason === "target" ? exit.price
      : fill(exit.price, sideSign(position.side), "close", costs.slippage);
    const result = tradeResult({
      side: position.side, quantity: position.quantity, entryFill: position.entryFill, exitFill, fee: costs.fee, funding,
    });
    return {
      ...position, exitFill, closedAt, reason: exit.reason, ambiguous: Boolean(exit.ambiguous),
      ...result, r: position.risk > 0 ? result.net / position.risk : null,
    };
  }

  function stats(trades, startBalance) {
    const ordered = [...trades].sort((a, b) => a.closedAt - b.closedAt);
    let balance = startBalance;
    let peak = startBalance;
    let maxDrawdown = 0;
    let streak = 0;
    let worstStreak = 0;
    for (const trade of ordered) {
      balance += trade.net;
      peak = Math.max(peak, balance);
      if (peak > 0) maxDrawdown = Math.max(maxDrawdown, (peak - balance) / peak);
      streak = trade.net < 0 ? streak + 1 : 0;
      worstStreak = Math.max(worstStreak, streak);
    }
    const sum = (key) => ordered.reduce((total, trade) => total + (trade[key] || 0), 0);
    const withR = ordered.filter((trade) => Number.isFinite(trade.r));
    const wins = ordered.filter((trade) => trade.net > 0).length;
    return {
      count: ordered.length, wins, winRate: ordered.length ? wins / ordered.length : null,
      net: sum("net"), gross: sum("gross"), fees: sum("fees"), funding: sum("funding"),
      averageR: withR.length ? withR.reduce((total, trade) => total + trade.r, 0) / withR.length : null,
      maxDrawdown, worstStreak, balance,
    };
  }

  function toCsv(trades) {
    const columns = [
      ["Источник", (t) => (t.source === "paper" ? "paper" : "вручную")], ["Монета", (t) => t.symbol],
      ["Направление", (t) => (t.side === "long" ? "лонг" : "шорт")], ["Количество", (t) => t.quantity],
      ["Вход", (t) => t.entryFill], ["Выход", (t) => t.exitFill],
      ["Открыта", (t) => new Date(t.openedAt).toISOString()], ["Закрыта", (t) => new Date(t.closedAt).toISOString()],
      ["До расходов", (t) => t.gross], ["Комиссии", (t) => t.fees], ["Funding", (t) => t.funding], ["Итог", (t) => t.net],
      ["R", (t) => t.r], ["По плану", (t) => (t.followed === null || t.followed === undefined ? "" : t.followed ? "да" : "нет")],
      ["Заметка", (t) => t.note],
    ];
    const cell = (value) => {
      if (value === null || value === undefined) return "";
      if (typeof value === "number") return String(Number(value.toFixed(8)));
      // Таблицы выполняют текст, который начинается с этих знаков, как формулу.
      const text = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
      return `"${text.replace(/"/g, '""')}"`;
    };
    const rows = [columns.map(([name]) => cell(name)), ...trades.map((trade) => columns.map(([, get]) => cell(get(trade))))];
    return `\uFEFF${rows.map((row) => row.join(",")).join("\r\n")}\r\n`;
  }

  function emptyState() {
    return {
      version: 1, startBalance: 1000, positions: [], trades: [],
      settings: { feePercent: 0.05, slippagePercent: 0.03 },
    };
  }

  /** Проверка сохранённых данных и импортированной копии. Ошибка вместо тихой порчи журнала. */
  function readState(value) {
    const fail = () => { throw new Error("Это не похоже на копию журнала MaBuy."); };
    if (!value || typeof value !== "object" || value.version !== 1) fail();
    const { startBalance, positions, trades, settings } = value;
    if (!isPrice(startBalance) || !Array.isArray(positions) || !Array.isArray(trades) || !settings) fail();
    if (![settings.feePercent, settings.slippagePercent].every((x) => Number.isFinite(x) && x >= 0 && x <= 5)) fail();
    const common = (t) => t && typeof t.id === "string" && typeof t.symbol === "string"
      && ["long", "short"].includes(t.side) && isPrice(t.quantity) && isPrice(t.entryFill) && Number.isFinite(t.openedAt);
    const goodPosition = (p) => common(p) && isPrice(p.stop) && (p.target === null || isPrice(p.target))
      && isPrice(p.margin) && isPrice(p.risk) && Number.isFinite(p.checkedAt);
    const goodTrade = (t) => common(t) && isPrice(t.exitFill)
      && [t.closedAt, t.gross, t.fees, t.funding, t.net].every(Number.isFinite);
    if (!positions.every(goodPosition) || !trades.every(goodTrade)) fail();
    return { version: 1, startBalance, positions, trades, settings: { feePercent: settings.feePercent, slippagePercent: settings.slippagePercent } };
  }

  globalThis.MaBuyCore = {
    MINUTE, HOUR, sideSign, fill, floorToStep, tradeResult, liquidationPrice, plan, candleExit, quoteExit,
    candleSegments, fundingCost, closeTrade, stats, toCsv, emptyState, readState,
  };
})();
