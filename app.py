import json
import math
import os
import random
from typing import List, Literal, Optional

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field
from streamlit_lightweight_charts import renderLightweightCharts

load_dotenv()

st.set_page_config(
    page_title="Forex Trading Leaked — ICT Chart",
    page_icon="📉",
    layout="wide",
)

# Free-tier-eligible Groq models (check Groq Console for current free-tier quotas/availability)
GROQ_FREE_MODELS = [
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


class Candle(BaseModel):
    time: int
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(default=100.0, ge=0)


class ICTZone(BaseModel):
    concept: Literal[
        "Bullish FVG",
        "Bearish FVG",
        "Bullish Order Block",
        "Bearish Order Block",
        "Buy-Side Liquidity",
        "Sell-Side Liquidity",
        "BOS Bullish",
        "BOS Bearish",
        "CHoCH Bullish",
        "CHoCH Bearish",
    ]
    start_time: int
    end_time: int
    top: float
    bottom: float
    mitigated: bool = False
    notes: str = ""


class TradeSetup(BaseModel):
    direction: Literal["LONG", "SHORT", "NO_TRADE"]
    entry: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit_1: Optional[float] = None
    take_profit_2: Optional[float] = None
    risk_reward: Optional[float] = None
    position_size_units: Optional[float] = None
    invalidation_rule: str
    rationale: str


class ICTAnalysis(BaseModel):
    symbol: str
    timeframe: str
    bias: Literal["BULLISH", "BEARISH", "RANGING"]
    dealing_range_high: float
    dealing_range_low: float
    equilibrium_50: float
    current_price_zone: Literal["PREMIUM", "DISCOUNT", "EQUILIBRIUM"]
    zones: List[ICTZone]
    setup: TradeSetup
    ai_narrative: Optional[str] = None


def generate_sample_candles(symbol: str, count: int = 120, seed: int = 42) -> List[Candle]:
    rng = random.Random(seed)
    base_map = {
        "EURUSD": (1.0820, 0.0007),
        "GBPUSD": (1.2710, 0.0009),
        "USDJPY": (153.40, 0.14),
        "XAUUSD": (2650.0, 4.5),
    }
    price, step = base_map.get(symbol.upper(), (1.1000, 0.0008))
    start_ts = 1765000000
    candles: List[Candle] = []

    for i in range(count):
        # Create structured impulses + pullbacks so BOS/CHoCH, FVGs, and OBs appear clearly
        wave = math.sin(i / 9.0) * step * 2.2
        impulse = (step * 2.6) if (i % 24 in (12, 13, 14)) else 0.0
        drift = rng.uniform(-step * 0.7, step * 0.85) + wave * 0.25 + impulse
        open_p = price
        close_p = max(open_p * 0.5, open_p + drift)
        wick_up = rng.uniform(0.1, 1.1) * step
        wick_dn = rng.uniform(0.1, 1.1) * step
        high_p = max(open_p, close_p) + wick_up
        low_p = max(0.0001, min(open_p, close_p) - wick_dn)

        candles.append(
            Candle(
                time=start_ts + i * 900,
                open=round(open_p, 5),
                high=round(high_p, 5),
                low=round(low_p, 5),
                close=round(close_p, 5),
                volume=round(rng.uniform(80, 450), 1),
            )
        )
        price = close_p

    return candles


def parse_uploaded_candles(raw_text: str) -> List[Candle]:
    data = json.loads(raw_text)
    items = data["candles"] if isinstance(data, dict) and "candles" in data else data
    return [Candle(**row) for row in items]


def detect_swing_points(candles: List[Candle], window: int = 2):
    swing_highs = []
    swing_lows = []
    n = len(candles)
    for i in range(window, n - window):
        high_val = candles[i].high
        low_val = candles[i].low
        if all(high_val > candles[j].high for j in range(i - window, i + window + 1) if j != i):
            swing_highs.append((i, candles[i].time, high_val))
        if all(low_val < candles[j].low for j in range(i - window, i + window + 1) if j != i):
            swing_lows.append((i, candles[i].time, low_val))
    return swing_highs, swing_lows


def analyze_ict(
    symbol: str,
    timeframe: str,
    candles: List[Candle],
    account_balance: float,
    risk_percent: float,
) -> ICTAnalysis:
    last_candle = candles[-1]
    last_time = last_candle.time
    current_price = last_candle.close

    swing_highs, swing_lows = detect_swing_points(candles, window=2)
    zones: List[ICTZone] = []

    # 1. Liquidity Pools (BSL above swing highs, SSL below swing lows)
    for _, t, sh in swing_highs[-4:]:
        swept = any(c.high > sh and c.time != t for c in candles)
        zones.append(
            ICTZone(
                concept="Buy-Side Liquidity",
                start_time=t,
                end_time=last_time,
                top=round(sh, 5),
                bottom=round(sh * 0.9998, 5),
                mitigated=swept,
                notes="Buy-side liquidity pool resting above swing high.",
            )
        )

    for _, t, sl in swing_lows[-4:]:
        swept = any(c.low < sl and c.time != t for c in candles)
        zones.append(
            ICTZone(
                concept="Sell-Side Liquidity",
                start_time=t,
                end_time=last_time,
                top=round(sl * 1.0002, 5),
                bottom=round(sl, 5),
                mitigated=swept,
                notes="Sell-side liquidity pool resting below swing low.",
            )
        )

    # 2. Fair Value Gaps (3-candle imbalance)
    for i in range(1, len(candles) - 1):
        prev_c = candles[i - 1]
        next_c = candles[i + 1]
        if next_c.low > prev_c.high:
            mitigated = any(c.low <= next_c.low for c in candles[i + 2 :])
            zones.append(
                ICTZone(
                    concept="Bullish FVG",
                    start_time=prev_c.time,
                    end_time=next_c.time,
                    top=round(next_c.low, 5),
                    bottom=round(prev_c.high, 5),
                    mitigated=mitigated,
                    notes="Bullish Fair Value Gap (imbalance).",
                )
            )
        if next_c.high < prev_c.low:
            mitigated = any(c.high >= next_c.high for c in candles[i + 2 :])
            zones.append(
                ICTZone(
                    concept="Bearish FVG",
                    start_time=prev_c.time,
                    end_time=next_c.time,
                    top=round(prev_c.low, 5),
                    bottom=round(next_c.high, 5),
                    mitigated=mitigated,
                    notes="Bearish Fair Value Gap (imbalance).",
                )
            )

    # 3. Market Structure (BOS / CHoCH) & Order Blocks
    bias: Literal["BULLISH", "BEARISH", "RANGING"] = "RANGING"
    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        _, prev_sh_t, prev_sh = swing_highs[-2]
        last_sh_idx, _, last_sh = swing_highs[-1]
        _, prev_sl_t, prev_sl = swing_lows[-2]
        last_sl_idx, _, last_sl = swing_lows[-1]

        if current_price > prev_sh:
            bias = "BULLISH"
            bos_label: Literal["BOS Bullish", "CHoCH Bullish"] = (
                "BOS Bullish" if last_sh > prev_sh else "CHoCH Bullish"
            )
            zones.append(
                ICTZone(
                    concept=bos_label,
                    start_time=prev_sh_t,
                    end_time=last_time,
                    top=round(prev_sh * 1.0001, 5),
                    bottom=round(prev_sh * 0.9999, 5),
                    mitigated=True,
                    notes="Bullish structural break above prior swing high.",
                )
            )
            down_candles = [
                c for c in candles[max(0, last_sh_idx - 6) : last_sh_idx] if c.close < c.open
            ]
            if down_candles:
                ob = down_candles[-1]
                zones.append(
                    ICTZone(
                        concept="Bullish Order Block",
                        start_time=ob.time,
                        end_time=last_time,
                        top=round(ob.high, 5),
                        bottom=round(ob.low, 5),
                        mitigated=any(c.low < ob.low for c in candles[last_sh_idx:]),
                        notes="Last down-close candle before bullish displacement.",
                    )
                )

        elif current_price < prev_sl:
            bias = "BEARISH"
            bear_label: Literal["BOS Bearish", "CHoCH Bearish"] = (
                "BOS Bearish" if last_sl < prev_sl else "CHoCH Bearish"
            )
            zones.append(
                ICTZone(
                    concept=bear_label,
                    start_time=prev_sl_t,
                    end_time=last_time,
                    top=round(prev_sl * 1.0001, 5),
                    bottom=round(prev_sl * 0.9999, 5),
                    mitigated=True,
                    notes="Bearish structural break below prior swing low.",
                )
            )
            up_candles = [
                c for c in candles[max(0, last_sl_idx - 6) : last_sl_idx] if c.close > c.open
            ]
            if up_candles:
                ob = up_candles[-1]
                zones.append(
                    ICTZone(
                        concept="Bearish Order Block",
                        start_time=ob.time,
                        end_time=last_time,
                        top=round(ob.high, 5),
                        bottom=round(ob.low, 5),
                        mitigated=any(c.high > ob.high for c in candles[last_sl_idx:]),
                        notes="Last up-close candle before bearish displacement.",
                    )
                )

    # 4. Dealing Range & 50% Equilibrium (Premium / Discount)
    lookback = candles[-20:]
    range_high = max(c.high for c in lookback)
    range_low = min(c.low for c in lookback)
    eq_50 = (range_high + range_low) / 2.0

    if current_price > eq_50 * 1.0004:
        price_zone: Literal["PREMIUM", "DISCOUNT", "EQUILIBRIUM"] = "PREMIUM"
    elif current_price < eq_50 * 0.9996:
        price_zone = "DISCOUNT"
    else:
        price_zone = "EQUILIBRIUM"

    # 5. Long / Short Setup & Stop Loss (where to stop before taking a larger loss)
    risk_amount = account_balance * (risk_percent / 100.0)
    bull_fvgs = [z for z in zones if z.concept == "Bullish FVG" and not z.mitigated]
    bear_fvgs = [z for z in zones if z.concept == "Bearish FVG" and not z.mitigated]
    bull_obs = [z for z in zones if z.concept == "Bullish Order Block" and not z.mitigated]
    bear_obs = [z for z in zones if z.concept == "Bearish Order Block" and not z.mitigated]
    bsl_targets = sorted([z.top for z in zones if z.concept == "Buy-Side Liquidity" and z.top > current_price])
    ssl_targets = sorted(
        [z.bottom for z in zones if z.concept == "Sell-Side Liquidity" and z.bottom < current_price],
        reverse=True,
    )

    if bias == "BULLISH" and (bull_fvgs or bull_obs):
        entry_zone = bull_fvgs[-1] if bull_fvgs else bull_obs[-1]
        entry_price = round((entry_zone.top + entry_zone.bottom) / 2.0, 5)
        stop_loss = round(min(entry_zone.bottom, range_low) * 0.9995, 5)
        risk_dist = max(abs(entry_price - stop_loss), 1e-5)
        tp1 = round(bsl_targets[0] if bsl_targets else entry_price + risk_dist * 2.0, 5)
        tp2 = round(bsl_targets[1] if len(bsl_targets) > 1 else entry_price + risk_dist * 3.0, 5)
        rr = round(max(tp1 - entry_price, 1e-5) / risk_dist, 2)
        units = round(risk_amount / risk_dist, 2)
        setup = TradeSetup(
            direction="LONG",
            entry=entry_price,
            stop_loss=stop_loss,
            take_profit_1=tp1,
            take_profit_2=tp2,
            risk_reward=rr,
            position_size_units=units,
            invalidation_rule=f"Stop out at {stop_loss} if price breaks below discount/OB invalidation.",
            rationale=f"Bullish structure ({price_zone}) seeking buy-side liquidity via {entry_zone.concept}.",
        )
    elif bias == "BEARISH" and (bear_fvgs or bear_obs):
        entry_zone = bear_fvgs[-1] if bear_fvgs else bear_obs[-1]
        entry_price = round((entry_zone.top + entry_zone.bottom) / 2.0, 5)
        stop_loss = round(max(entry_zone.top, range_high) * 1.0005, 5)
        risk_dist = max(abs(stop_loss - entry_price), 1e-5)
        tp1 = round(ssl_targets[0] if ssl_targets else entry_price - risk_dist * 2.0, 5)
        tp2 = round(ssl_targets[1] if len(ssl_targets) > 1 else entry_price - risk_dist * 3.0, 5)
        rr = round(max(entry_price - tp1, 1e-5) / risk_dist, 2)
        units = round(risk_amount / risk_dist, 2)
        setup = TradeSetup(
            direction="SHORT",
            entry=entry_price,
            stop_loss=stop_loss,
            take_profit_1=tp1,
            take_profit_2=tp2,
            risk_reward=rr,
            position_size_units=units,
            invalidation_rule=f"Stop out at {stop_loss} if price breaks above premium/OB invalidation.",
            rationale=f"Bearish structure ({price_zone}) seeking sell-side liquidity via {entry_zone.concept}.",
        )
    else:
        setup = TradeSetup(
            direction="NO_TRADE",
            invalidation_rule=f"Stay out between {round(range_low, 5)} and {round(range_high, 5)} until displacement + FVG/OB forms.",
            rationale="Structure lacks clean ICT entry + stop confluence; avoid mid-range chop.",
        )

    return ICTAnalysis(
        symbol=symbol.upper(),
        timeframe=timeframe,
        bias=bias,
        dealing_range_high=round(range_high, 5),
        dealing_range_low=round(range_low, 5),
        equilibrium_50=round(eq_50, 5),
        current_price_zone=price_zone,
        zones=zones[-16:],
        setup=setup,
    )


def get_groq_api_key() -> Optional[str]:
    if os.getenv("GROQ_API_KEY"):
        return os.getenv("GROQ_API_KEY")
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


def generate_groq_commentary(analysis: ICTAnalysis, model_name: str) -> str:
    api_key = get_groq_api_key()
    if not api_key:
        return "Add `GROQ_API_KEY` in environment variables or Streamlit Secrets to enable Groq commentary."

    client = Groq(api_key=api_key)
    payload = {
        "symbol": analysis.symbol,
        "timeframe": analysis.timeframe,
        "bias": analysis.bias,
        "price_zone": analysis.current_price_zone,
        "equilibrium_50": analysis.equilibrium_50,
        "setup": analysis.setup.model_dump(),
        "zones": [z.model_dump() for z in analysis.zones[-6:]],
    }

    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.2,
        max_tokens=300,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an ICT market structure coach for 'Forex Trading Leaked'. "
                    "Explain the ICT bias, premium/discount context, long/short entry plan, "
                    "exact stop-loss level where the trader must stop before taking a larger loss, "
                    "and risk management in under 130 words. Educational only, not financial advice."
                ),
            },
            {
                "role": "user",
                "content": f"ICT analysis data:\n{json.dumps(payload)}",
            },
        ],
    )
    return resp.choices[0].message.content or "No commentary returned."


def build_tradingview_chart(candles: List[Candle], analysis: ICTAnalysis, selected_concepts: List[str]):
    candle_series = [
        {
            "time": c.time,
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
        }
        for c in candles
    ]

    markers = []
    for z in analysis.zones:
        if z.concept not in selected_concepts:
            continue
        is_bull = "Bullish" in z.concept or "Buy-Side" in z.concept
        markers.append(
            {
                "time": z.start_time,
                "position": "belowBar" if is_bull else "aboveBar",
                "color": "#26a69a" if is_bull else "#ef5350",
                "shape": "arrowUp" if is_bull else "arrowDown",
                "text": z.concept,
            }
        )

    if analysis.setup.entry is not None:
        is_long = analysis.setup.direction == "LONG"
        markers.append(
            {
                "time": candles[-1].time,
                "position": "belowBar" if is_long else "aboveBar",
                "color": "#00e676" if is_long else "#ff5252",
                "shape": "arrowUp" if is_long else "arrowDown",
                "text": f"{analysis.setup.direction} @ {analysis.setup.entry}",
            }
        )

    markers.sort(key=lambda m: m["time"])

    price_lines = [
        {
            "price": analysis.equilibrium_50,
            "color": "#f59e0b",
            "lineWidth": 1,
            "lineStyle": 2,
            "axisLabelVisible": True,
            "title": "EQ 50% (Prem/Disc)",
        }
    ]

    if analysis.setup.entry is not None:
        price_lines.append(
            {
                "price": analysis.setup.entry,
                "color": "#22c55e" if analysis.setup.direction == "LONG" else "#f97316",
                "lineWidth": 2,
                "lineStyle": 0,
                "axisLabelVisible": True,
                "title": f"ENTRY ({analysis.setup.direction})",
            }
        )
    if analysis.setup.stop_loss is not None:
        price_lines.append(
            {
                "price": analysis.setup.stop_loss,
                "color": "#ef4444",
                "lineWidth": 2,
                "lineStyle": 1,
                "axisLabelVisible": True,
                "title": "STOP LOSS (Invalidation)",
            }
        )
    if analysis.setup.take_profit_1 is not None:
        price_lines.append(
            {
                "price": analysis.setup.take_profit_1,
                "color": "#38bdf8",
                "lineWidth": 2,
                "lineStyle": 2,
                "axisLabelVisible": True,
                "title": "TP1 Liquidity Target",
            }
        )

    return [
        {
            "chart": {
                "height": 500,
                "layout": {
                    "background": {"type": "solid", "color": "#0b0f17"},
                    "textColor": "#d1d5db",
                },
                "grid": {
                    "vertLines": {"color": "rgba(148, 163, 184, 0.10)"},
                    "horzLines": {"color": "rgba(148, 163, 184, 0.10)"},
                },
                "crosshair": {"mode": 0},
                "timeScale": {"timeVisible": True, "secondsVisible": False},
            },
            "series": [
                {
                    "type": "Candlestick",
                    "data": candle_series,
                    "options": {
                        "upColor": "#26a69a",
                        "downColor": "#ef5350",
                        "borderVisible": False,
                        "wickUpColor": "#26a69a",
                        "wickDownColor": "#ef5350",
                        "priceFormat": {
                            "type": "price",
                            "precision": 5,
                            "minMove": 0.00001,
                        },
                    },
                    "markers": markers,
                    "priceLines": price_lines,
                }
            ],
        }
    ]


# --- Sidebar Controls ---
st.sidebar.title("Forex Trading Leaked")
st.sidebar.caption("ICT Market Structure + Groq Free Tier")

symbol = st.sidebar.selectbox("Pair / Symbol", ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD"])
timeframe = st.sidebar.selectbox("Timeframe", ["5m", "15m", "1h", "4h"], index=1)
candle_count = st.sidebar.slider("Candles", min_value=50, max_value=250, value=120, step=10)
seed = st.sidebar.number_input("Sample Market Seed", min_value=1, max_value=9999, value=42)

account_balance = st.sidebar.number_input("Account Balance ($)", min_value=100.0, value=10000.0, step=500.0)
risk_percent = st.sidebar.slider("Risk per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)

groq_model = st.sidebar.selectbox("Groq Free Model", GROQ_FREE_MODELS, index=0)
use_groq = st.sidebar.checkbox("Generate Groq AI Breakdown", value=False)

uploaded_json = st.sidebar.file_uploader("Upload OHLCV JSON (optional)", type=["json"])

all_concepts = [
    "Bullish FVG",
    "Bearish FVG",
    "Bullish Order Block",
    "Bearish Order Block",
    "Buy-Side Liquidity",
    "Sell-Side Liquidity",
    "BOS Bullish",
    "BOS Bearish",
    "CHoCH Bullish",
    "CHoCH Bearish",
]
selected_concepts = st.sidebar.multiselect("Highlight ICT Concepts on Chart", all_concepts, default=all_concepts)

# --- Load Candles & Analyze ---
if uploaded_json is not None:
    try:
        candles = parse_uploaded_candles(uploaded_json.getvalue().decode("utf-8"))
        if len(candles) < 25:
            st.error("Uploaded JSON needs at least 25 candles.")
            st.stop()
    except Exception as exc:
        st.error(f"Invalid candle JSON: {exc}")
        st.stop()
else:
    candles = generate_sample_candles(symbol=symbol, count=candle_count, seed=int(seed))

analysis = analyze_ict(
    symbol=symbol,
    timeframe=timeframe,
    candles=candles,
    account_balance=account_balance,
    risk_percent=risk_percent,
)

if use_groq and st.button("Run Groq Setup Analysis"):
    with st.spinner("Calling Groq..."):
        analysis.ai_narrative = generate_groq_commentary(analysis, groq_model)

# --- Main Layout ---
st.title(f"Forex Trading Leaked — {analysis.symbol} ({analysis.timeframe})")

m1, m2, m3, m4 = st.columns(4)
m1.metric("ICT Bias", analysis.bias)
m2.metric("Dealing Zone", analysis.current_price_zone)
m3.metric("Equilibrium (50%)", analysis.equilibrium_50)
m4.metric("Action", analysis.setup.direction)

chart_cfg = build_tradingview_chart(candles, analysis, selected_concepts)
renderLightweightCharts(chart_cfg, key=f"tv_{symbol}_{timeframe}_{candle_count}_{seed}")

col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("Long / Short & Stop-Loss Plan")
    st.write(f"**Direction:** `{analysis.setup.direction}`")
    st.write(f"**Entry Price:** `{analysis.setup.entry if analysis.setup.entry is not None else 'Wait for confirmation'}`")
    st.write(f"**Stop Loss (Stop Before Larger Loss):** `{analysis.setup.stop_loss if analysis.setup.stop_loss is not None else 'N/A'}`")
    st.write(f"**Take Profit 1 / TP2:** `{analysis.setup.take_profit_1 or 'N/A'}` / `{analysis.setup.take_profit_2 or 'N/A'}`")
    st.write(f"**Risk : Reward:** `{analysis.setup.risk_reward or 'N/A'}` | **Est. Units:** `{analysis.setup.position_size_units or 'N/A'}`")
    st.warning(analysis.setup.invalidation_rule)
    st.caption(analysis.setup.rationale)

with col_right:
    st.subheader("Detected ICT Zones")
    filtered_zones = [z.model_dump() for z in analysis.zones if z.concept in selected_concepts]
    if filtered_zones:
        st.dataframe(filtered_zones, use_container_width=True, hide_index=True)
    else:
        st.info("No zones match the selected ICT filter.")

if analysis.ai_narrative:
    st.subheader("Groq ICT Commentary")
    st.info(analysis.ai_narrative)

st.caption(
    "Disclaimer: Forex trading carries substantial risk of loss. Algorithmic ICT structure detection and AI commentary are for educational and analytical purposes only, not financial advice."
)