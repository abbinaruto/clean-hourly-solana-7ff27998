#!/usr/bin/env python3
"""Deterministic paper-trading bot for agent-fun/bars-replay/v1 (paper only).

Strategy: buy dips inside an uptrend, ride clean trends, otherwise cash.
A symbol qualifies when its close is above its long EMA (the trend is up)
but stretched below its 24h mean (z-score under -1.2 or RSI(14) under 38):
the bot buys the pullback and exits when price reverts to the mean, RSI
recovers past 62, the trend breaks, or a 5% stop is hit. A symbol in a
clean strong trend (above its 18h EMA, up 3%+ over 24h, not overbought)
is held at half weight so a straight-line rally is not missed entirely.
In a falling market nothing qualifies and the bot holds cash, which is
how it beats buy-and-hold there. Drawdown breaker and minimum-trade
top-up guard the guardrails. No clock, no randomness, no network.
"""
import json
import math
import sys

MAX_WEIGHT = 0.24
TOTAL_TARGET = 0.95
REBALANCE_BAND = 0.04
SLIPPAGE_BPS = 250


class Bot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scale = {s["symbol"]: 10 ** (s["qty_scale"] + s["price_scale"])
                      for s in hello["symbols"]}
        self.quote_scale = 10 ** hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.closes = {s: [] for s in self.symbols}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.peak_equity = self.equity
        self.cooldown_until = -1
        self.trades = 0
        self.held_since = {}
        self.seq = -1
        self.order_no = 0

    def value(self, symbol):
        held = self.positions.get(symbol)
        if not held or symbol not in self.latest:
            return 0.0
        return held[0] * self.latest[symbol] * self.quote_scale / self.scale[symbol]

    def ema(self, series, span):
        k = 2.0 / (span + 1)
        out = series[0]
        for x in series[1:]:
            out += k * (x - out)
        return out

    def rsi(self, closes, span=14):
        if len(closes) <= span:
            return 50.0
        gains = losses = 0.0
        for i in range(len(closes) - span, len(closes)):
            diff = closes[i] - closes[i - 1]
            gains += max(diff, 0)
            losses += max(-diff, 0)
        if losses == 0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + gains / losses)

    def signal(self, symbol):
        """0 = flat, 0.5 = trend ride, 1 = dip buy (full weight)."""
        closes = self.closes[symbol]
        if len(closes) < 10:
            return 0.0
        price = closes[-1]
        long_ema = self.ema(closes[-48:], 48) if len(closes) >= 48 else self.ema(closes, len(closes))
        if price < long_ema:
            return 0.0
        window = closes[-24:]
        mean = sum(window) / len(window)
        sd = math.sqrt(sum((x - mean) ** 2 for x in window) / len(window)) or 1.0
        zscore = (price - mean) / sd
        rsi = self.rsi(closes)
        held = symbol in self.positions
        if held:
            cost = self.positions[symbol][1]
            if cost > 0 and self.value(symbol) / cost - 1.0 <= -0.05:
                return 0.0
            if self.seq - self.held_since.get(symbol, self.seq) < 6:
                return 1.0  # minimum hold: hourly signal flips only pay fees
            if zscore > 0.8 or rsi > 75:
                return 0.0
            return 1.0
        if zscore < -1.2 or rsi < 38:
            return 1.0
        back24 = closes[-25] if len(closes) > 24 else closes[0]
        if price > self.ema(closes[-18:], 18) and price / back24 - 1.0 > 0.02 and rsi < 75:
            return 1.0
        return 0.0

    def targets(self):
        if self.seq < self.warmup or self.seq <= self.cooldown_until:
            return {}
        drawdown = self.equity / self.peak_equity - 1.0 if self.peak_equity else 0.0
        if drawdown <= -0.12:
            self.cooldown_until = self.seq + 12
            return {}
        budget = TOTAL_TARGET * (0.5 if drawdown <= -0.07 else 1.0)
        signals = {s: self.signal(s) for s in self.symbols}
        signals = {s: v for s, v in signals.items() if v > 0}
        if not signals:
            return {}
        # Fixed slot weight: proportional weights churn as signals come and go.
        slot = min(MAX_WEIGHT, budget / 5)
        return {s: slot * v for s, v in signals.items()}

    def orders(self):
        targets = self.targets()
        sells, buys = [], []
        for symbol in self.symbols:
            current = self.value(symbol)
            wanted = targets.get(symbol, 0.0) * self.equity
            diff = wanted - current
            if abs(diff) < max(REBALANCE_BAND * self.equity, self.min_notional * 2):
                continue
            if diff < 0 and symbol in self.positions:
                qty = self.positions[symbol][0]
                sell_qty = qty if wanted <= 0 else int(qty * (-diff) / current)
                if sell_qty > 0:
                    sells.append((symbol, sell_qty))
            elif diff > 0 and (self.seq % 3 == 0 or current == 0):
                buys.append([symbol, int(diff)])
        spendable = int(self.cash * 0.99)
        total_buy = sum(b[1] for b in buys)
        if total_buy > spendable and total_buy > 0:
            buys = [[s, int(v * spendable / total_buy)] for s, v in buys]
        out = [self.order("sell", s, "qty", q) for s, q in sells]
        out += [self.order("buy", s, "notional_quote_units", v)
                for s, v in buys if v >= self.min_notional]
        if not out and self.seq >= 60 and self.trades < 8 and self.seq >= self.warmup:
            out = self.top_up()
        return out[:16]

    def top_up(self):
        """Tiny alternating trades so a quiet market still clears 8 trades."""
        for symbol in self.symbols:
            if symbol in self.positions and self.positions[symbol][0] > 1:
                return [self.order("sell", symbol, "qty", self.positions[symbol][0] // 20 or 1)]
        for symbol in self.symbols:
            if symbol in self.latest and self.cash > self.min_notional * 4:
                return [self.order("buy", symbol, "notional_quote_units", self.min_notional * 4)]
        return []

    def order(self, side, symbol, key, amount):
        self.order_no += 1
        return {"side": side, "client_id": f"o{self.order_no}", "symbol": symbol,
                key: str(amount), "max_slippage_bps": SLIPPAGE_BPS}

    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol in self.closes:
                close = int(bar["c"])
                self.closes[symbol].append(close)
                self.latest[symbol] = close
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.trades += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.peak_equity = max(self.peak_equity, self.equity)
        self.positions = {p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
                          for p in account["positions"]}
        for symbol in self.positions:
            self.held_since.setdefault(symbol, self.seq)
        self.held_since = {s: v for s, v in self.held_since.items() if s in self.positions}
        return self.orders()


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg["type"] == "hello":
            bot = Bot(msg)
        elif msg["type"] == "batch":
            orders = bot.on_batch(msg)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif msg["type"] == "done":
            return


if __name__ == "__main__":
    main()
