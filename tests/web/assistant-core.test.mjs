// Запуск: node --test tests/web/*.mjs
import test from "node:test";
import assert from "node:assert/strict";
import "../../public/assistant-core.js";

const core = globalThis.MaBuyCore;
const near = (actual, expected, eps = 1e-9) => assert.ok(Math.abs(actual - expected) <= eps, `${actual} != ${expected}`);
const base = {
  deposit: 1000, riskPercent: 1, side: "long", entry: 100, stop: 95, target: 110, leverage: 3,
  fee: 0.0005, slippage: 0.0003, symbol: "SOLUSDT", rules: null,
};
const position = (extra = {}) => ({
  id: "a", symbol: "SOLUSDT", side: "long", quantity: 2, entryFill: 100, stop: 95, target: 110,
  openedAt: 1000, checkedAt: 60000, margin: 100, risk: 10, ...extra,
});

test("потеря на стопе равна выбранному риску вместе с расходами", () => {
  for (const side of ["long", "short"]) {
    const input = side === "long" ? base : { ...base, side, stop: 105, target: 90 };
    const plan = core.plan(input);
    assert.ok(plan.ok, plan.errors.join());
    near(plan.loss, 10, 1e-9);
    assert.ok(plan.costs > 0);
  }
});

test("пример, посчитанный руками", () => {
  // Вход 100.03, выход 94.9715, комиссии 0.0005 * 195.0015 = 0.09750075, убыток на монету 5.15600075.
  const plan = core.plan(base);
  near(plan.quantity, 10 / 5.15600075, 1e-9);
  near(plan.margin, plan.quantity * 100.03 / 3, 1e-9);
});

test("округление количества не увеличивает риск", () => {
  const plan = core.plan({ ...base, rules: { step: 0.01, minNotional: 5 } });
  assert.equal(plan.quantity, 1.93);
  assert.ok(plan.loss <= 10);
  assert.equal(core.floorToStep(0.3, 0.1), 0.3);
  assert.equal(core.floorToStep(7, 1), 7);
});

test("в точке безубыточности итог равен нулю", () => {
  for (const side of ["long", "short"]) {
    const sign = core.sideSign(side);
    const plan = core.plan(side === "long" ? base : { ...base, side, stop: 105, target: 90 });
    const exitFill = core.fill(plan.breakEven, sign, "close", base.slippage);
    near(core.tradeResult({ side, quantity: 1, entryFill: plan.entryFill, exitFill, fee: base.fee }).net, 0, 1e-9);
  }
});

test("опасные и неверные планы отклоняются", () => {
  const bad = [
    { stop: 101 }, { target: 99 }, { deposit: 0 }, { riskPercent: 0 }, { stop: NaN }, { leverage: 0 },
    { target: NaN }, { entry: null }, { side: "short" },
    { leverage: 50 }, // ликвидация раньше стопа
    { stop: 99.9, leverage: 1 }, // не хватает залога
    { rules: { step: 1, minNotional: 1000 } },
  ];
  for (const change of bad) assert.equal(core.plan({ ...base, ...change }).ok, false, JSON.stringify(change));
});

test("слишком близкая цель даёт предупреждение", () => {
  const plan = core.plan({ ...base, target: 100.1 });
  assert.ok(plan.ok && plan.profit < 0 && plan.requiredWinRate === null);
  assert.ok(plan.warnings.some((text) => text.includes("Цель слишком близко")));
});

test("свеча: стоп, цель, обе цены и разрыв", () => {
  const candle = (open, high, low) => ({ open, high, low });
  assert.equal(core.candleExit(position(), candle(100, 105, 96)), null);
  assert.deepEqual(core.candleExit(position(), candle(100, 111, 96)), { reason: "target", price: 110, ambiguous: false });
  assert.deepEqual(core.candleExit(position(), candle(100, 111, 94)), { reason: "stop", price: 95, ambiguous: true });
  assert.deepEqual(core.candleExit(position(), candle(90, 111, 89)), { reason: "stop", price: 90, ambiguous: false });
  const short = position({ side: "short", stop: 105, target: 90 });
  assert.equal(core.candleExit(short, candle(100, 106, 99)).reason, "stop");
  assert.equal(core.candleExit(short, candle(100, 101, 89)).reason, "target");
  assert.equal(core.candleExit(position({ target: null }), candle(100, 1000, 99)), null);
});

test("лонг закрывается по bid, шорт по ask", () => {
  assert.equal(core.quoteExit(position(), { bid: 95.1, ask: 94 }), null);
  assert.equal(core.quoteExit(position(), { bid: 94, ask: 96 }).price, 94);
  assert.equal(core.quoteExit(position({ side: "short", stop: 105, target: 90 }), { bid: 104, ask: 105 }).reason, "stop");
});

test("после перерыва проверяются все минуты без пропусков", () => {
  const start = Date.UTC(2026, 0, 1, 10, 7, 30);
  for (const length of [20000, 90000, 5 * core.HOUR, 40 * 24 * core.HOUR]) {
    const segments = core.candleSegments(start, start + length);
    let cursor = Math.ceil(start / core.MINUTE) * core.MINUTE;
    for (const segment of segments) { assert.equal(segment.from, cursor); cursor = segment.to; }
    if (segments.length) assert.equal(cursor, Math.floor((start + length) / core.MINUTE) * core.MINUTE);
  }
  assert.equal(core.candleSegments(start, start + 40 * 24 * core.HOUR).length, 3);
});

test("funding: лонг платит при положительной ставке, границы по времени верны", () => {
  const rates = [1000, 2000, 3000].map((time) => ({ time, rate: 0.001, price: 100 }));
  near(core.fundingCost(position(), rates, 2000), 0.2);
  near(core.fundingCost(position({ side: "short" }), rates, 3000), -0.4);
});

test("закрытие сделки: деньги и R сходятся", () => {
  const trade = core.closeTrade(position(), { reason: "stop", price: 95 }, 5000, 0.5, { fee: 0.0005, slippage: 0.0003 });
  near(trade.exitFill, 94.9715);
  near(trade.net, 2 * (94.9715 - 100) - 2 * 0.0005 * 194.9715 - 0.5);
  near(trade.r, trade.net / 10);
  assert.equal(core.closeTrade(position(), { reason: "target", price: 110 }, 1, 0, { fee: 0, slippage: 0.1 }).exitFill, 110);
});

test("статистика", () => {
  const nets = [100, -50, -50, 25];
  const trades = nets.map((net, i) => ({ net, gross: net + 1, fees: 1, funding: 0, r: net / 50, closedAt: i }));
  const result = core.stats([...trades].reverse(), 1000);
  assert.equal(result.balance, 1025);
  assert.equal(result.worstStreak, 2);
  near(result.maxDrawdown, 100 / 1100);
  near(result.winRate, 0.5);
  near(result.averageR, 0.125);
  assert.equal(core.stats([], 1000).winRate, null);
});

test("CSV не даёт заметке стать формулой", () => {
  const trade = { ...position(), source: "manual", exitFill: 101, closedAt: 2, gross: -1, fees: 0, funding: 0, net: -1, r: null, note: '=1+1,"x"' };
  const csv = core.toCsv([trade]);
  assert.ok(csv.includes(`"'=1+1,""x"""`));
  assert.ok(csv.includes(",-1,"));
});

test("повреждённая копия отклоняется", () => {
  const state = core.emptyState();
  assert.deepEqual(core.readState(JSON.parse(JSON.stringify(state))), state);
  const good = { ...state, positions: [position()] };
  assert.equal(core.readState(good).positions.length, 1);
  for (const bad of [null, {}, { ...state, version: 2 }, { ...state, startBalance: "1000" },
    { ...state, positions: [position({ stop: null })] }, { ...state, trades: [position()] },
    { ...state, settings: { feePercent: -1, slippagePercent: 0 } }]) assert.throws(() => core.readState(bad));
});
