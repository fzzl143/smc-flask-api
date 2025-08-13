import requests
import pandas as pd
import numpy as np
from flask import Flask, jsonify
import os

app = Flask(__name__)

def get_binance_ohlc(symbol="BTCUSDT", interval="5m", limit=100):
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    data = requests.get(url).json()
    df = pd.DataFrame(data, columns=[
        "timestamp", "open", "high", "low", "close", "volume", "close_time",
        "quote_asset_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"
    ])
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["close"] = df["close"].astype(float)
    df["volume"] = df["volume"].astype(float)
    return df

def calculate_rsi(df, period=14):
    delta = df["close"].diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(window=period).mean()
    avg_loss = pd.Series(loss).rolling(window=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return round(rsi.iloc[-1], 2)

def detect_fvg(df):
    fvg_list = []
    for i in range(2, len(df)):
        if df["low"].iloc[i] > df["high"].iloc[i-2]:  # Bullish gap
            fvg_list.append({
                "type": "Bullish",
                "gap_low": df["high"].iloc[i-2],
                "gap_high": df["low"].iloc[i]
            })
        elif df["high"].iloc[i] < df["low"].iloc[i-2]:  # Bearish gap
            fvg_list.append({
                "type": "Bearish",
                "gap_low": df["high"].iloc[i],
                "gap_high": df["low"].iloc[i-2]
            })
    return fvg_list[-1] if fvg_list else None

def detect_swing(df, lookback=3):
    highs = df["high"].rolling(window=lookback).max()
    lows = df["low"].rolling(window=lookback).min()
    return highs.iloc[-1], lows.iloc[-1]

def detect_order_block(df):
    last_candle = df.iloc[-2]
    if last_candle["close"] > last_candle["open"]:  # Bullish OB
        return {"type": "Bullish", "price": last_candle["open"]}
    else:
        return {"type": "Bearish", "price": last_candle["open"]}

def detect_wick_liquidity(df):
    # Detect wick liquidity sweep in last candle
    last_candle = df.iloc[-1]
    body_high = max(last_candle["open"], last_candle["close"])
    body_low = min(last_candle["open"], last_candle["close"])

    wick_above = last_candle["high"] - body_high
    wick_below = body_low - last_candle["low"]

    # Liquidity sweep means wick breaks previous swing high or low
    prev_high = df["high"].iloc[-2]
    prev_low = df["low"].iloc[-2]

    sweep_above = wick_above > 0 and last_candle["high"] > prev_high
    sweep_below = wick_below > 0 and last_candle["low"] < prev_low

    liquidity = {
        "wick_above": round(wick_above, 5),
        "wick_below": round(wick_below, 5),
        "liquidity_sweep_above": sweep_above,
        "liquidity_sweep_below": sweep_below
    }

    return liquidity

def process_timeframe(symbol, interval, limit):
    df = get_binance_ohlc(symbol, interval, limit)
    rsi = calculate_rsi(df)
    avg_volume = round(df["volume"].mean(), 2)
    swing_high, swing_low = detect_swing(df)
    fvg = detect_fvg(df)
    order_block = detect_order_block(df)
    last_close = df["close"].iloc[-1]
    liquidity = detect_wick_liquidity(df)

    # Trend strength based on RSI distance from 50
    rsi_strength = abs(rsi - 50)
    if rsi > 60:
        trend_strength = "Strong Bullish"
    elif rsi > 50:
        trend_strength = "Weak Bullish"
    elif rsi < 40:
        trend_strength = "Strong Bearish"
    elif rsi < 50:
        trend_strength = "Weak Bearish"
    else:
        trend_strength = "Neutral"

    return {
        "last_close": last_close,
        "rsi": rsi,
        "rsi_strength": trend_strength,
        "avg_volume": avg_volume,
        "swing_high": swing_high,
        "swing_low": swing_low,
        "fvg": fvg,
        "order_block": order_block,
        "liquidity": liquidity
    }

def trend_alignment(data):
    bullish = all([
        data[tf]["rsi"] > 50 and data[tf]["order_block"]["type"] == "Bullish"
        for tf in ["4H", "1H", "15M"]
    ])
    bearish = all([
        data[tf]["rsi"] < 50 and data[tf]["order_block"]["type"] == "Bearish"
        for tf in ["4H", "1H", "15M"]
    ])

    strength_list = [data[tf]["rsi_strength"] for tf in ["4H", "1H", "15M"]]
    strong_bull = all("Strong Bullish" == s for s in strength_list)
    weak_bull = all(s in ["Strong Bullish", "Weak Bullish"] for s in strength_list)
    strong_bear = all("Strong Bearish" == s for s in strength_list)
    weak_bear = all(s in ["Strong Bearish", "Weak Bearish"] for s in strength_list)

    if bullish:
        if strong_bull:
            return "Bullish Strong"
        elif weak_bull:
            return "Bullish Weak"
        else:
            return "Bullish"
    elif bearish:
        if strong_bear:
            return "Bearish Strong"
        elif weak_bear:
            return "Bearish Weak"
        else:
            return "Bearish"
    else:
        return "No clear trend alignment"

def detect_bos(data):
    swing_5m_high = data["5M"]["swing_high"]
    swing_1h_high = data["1H"]["swing_high"]
    swing_5m_low = data["5M"]["swing_low"]
    swing_1h_low = data["1H"]["swing_low"]

    if swing_5m_high > swing_1h_high:
        return f"Bullish BOS above {swing_1h_high:.2f}"
    elif swing_5m_low < swing_1h_low:
        return f"Bearish BOS below {swing_1h_low:.2f}"
    else:
        return "No BOS detected"

def demand_supply_zones(data):
    demand = []
    supply = []
    for tf in ["4H", "1H", "15M", "5M"]:
        ob = data[tf]["order_block"]
        price = ob["price"]
        if ob["type"] == "Bullish":
            demand.append((round(price * 0.998, 2), round(price * 1.002, 2)))  # ±0.2% buffer
        else:
            supply.append((round(price * 0.998, 2), round(price * 1.002, 2)))
    return {"demand": demand, "supply": supply}

def possible_trade_area(data):
    # Based on demand zones and liquidity sweep, find possible buy/sell zones
    demand = demand_supply_zones(data)["demand"]
    supply = demand_supply_zones(data)["supply"]

    buy_zones = []
    sell_zones = []

    for d_zone in demand:
        buy_zones.append(d_zone)

    for s_zone in supply:
        sell_zones.append(s_zone)

    # You can enhance this logic by checking liquidity sweeps etc
    return {"buy": buy_zones, "sell": sell_zones}

def current_price(symbol="BTCUSDT"):
    url = f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}"
    data = requests.get(url).json()
    return float(data["price"])

@app.route("/smc-mtf", methods=["GET"])
@app.route("/", methods=["GET"])
def smc_mtf():
    symbol = "BTCUSDT"
    data = {
        "4H": process_timeframe(symbol, "4h", 50),
        "1H": process_timeframe(symbol, "1h", 100),
        "15M": process_timeframe(symbol, "15m", 200),
        "5M": process_timeframe(symbol, "5m", 300)
    }

    trend = trend_alignment(data)
    bos = detect_bos(data)
    zones = demand_supply_zones(data)
    trade_area = possible_trade_area(data)
    price_now = current_price(symbol)

    liquidity_summary = {
        "above_high": any([data[tf]["liquidity"]["liquidity_sweep_above"] for tf in data]),
        "below_low": any([data[tf]["liquidity"]["liquidity_sweep_below"] for tf in data])
    }

    response = {
        "current_price": price_now,
        "4H": data["4H"],
        "1H": data["1H"],
        "15M": data["15M"],
        "5M": data["5M"],
        "trend_alignment": trend,
        "bos": bos,
        "demand_supply": zones,
        "possible_trade_area": trade_area,
        "liquidity_summary": liquidity_summary
    }

    return jsonify(response)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)
