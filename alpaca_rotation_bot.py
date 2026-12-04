import os
import re
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

load_dotenv()

DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")
ALPACA_API_KEY = (os.getenv("ALPACA_API_KEY") or "").strip()
ALPACA_SECRET_KEY = (os.getenv("ALPACA_SECRET_KEY") or "").strip()
ALPACA_PAPER = os.getenv("ALPACA_PAPER", "true").lower() in ("1", "true", "yes")

ACCOUNT_VALUE_GBP = float(os.getenv("ETF_ACCOUNT_VALUE_GBP", "1000.0"))
MAX_ALLOCATION_PCT = float(os.getenv("ETF_MAX_ALLOCATION_PCT", "0.90"))
TOP_N_ROTATE = int(os.getenv("ETF_ROTATION_TOP_N", "4"))
MIN_FLOW_SCORE_ENTER = float(os.getenv("ETF_MIN_FLOW_SCORE_ENTER", "0.20"))
MIN_ORDER_USD = float(os.getenv("ETF_MIN_ORDER_USD", "25.0"))
EXECUTE_ALPACA_TRADES = os.getenv("ALPACA_EXECUTE_TRADES", "true").lower() in ("1", "true", "yes")
QUEUE_WHEN_CLOSED = os.getenv("ALPACA_QUEUE_WHEN_CLOSED", "true").lower() in ("1", "true", "yes")
STATE_FILE = os.getenv("ETF_ROTATION_STATE_FILE", "alpaca_rotation_state.json")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FREE_MODELS = [GROQ_MODEL, "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}

UNIVERSE = [
    {"ticker": "SPY", "label": "S&P 500", "group": "INDICES", "tradable": True},
    {"ticker": "QQQ", "label": "Nasdaq 100", "group": "INDICES", "tradable": True},
    {"ticker": "IWM", "label": "Russell 2000", "group": "INDICES", "tradable": True},
    {"ticker": "DIA", "label": "Dow", "group": "INDICES", "tradable": True},
    {"ticker": "EWU", "label": "UK (US ETF)", "group": "INDICES", "tradable": True},
    {"ticker": "EFA", "label": "Developed ex-US", "group": "INDICES", "tradable": True},
    {"ticker": "EEM", "label": "Emerging mkts", "group": "INDICES", "tradable": True},
    {"ticker": "XLK", "label": "Technology", "group": "SECTORS", "tradable": True},
    {"ticker": "XLI", "label": "Industrials", "group": "SECTORS", "tradable": True},
    {"ticker": "XLU", "label": "Utilities", "group": "SECTORS", "tradable": True},
    {"ticker": "XLC", "label": "Communication", "group": "SECTORS", "tradable": True},
    {"ticker": "XLY", "label": "Discretionary", "group": "SECTORS", "tradable": True},
    {"ticker": "XLP", "label": "Staples", "group": "SECTORS", "tradable": True},
    {"ticker": "XLB", "label": "Materials", "group": "SECTORS", "tradable": True},
    {"ticker": "XLRE", "label": "Real estate", "group": "SECTORS", "tradable": True},
    {"ticker": "XLV", "label": "Health care", "group": "SECTORS", "tradable": True},
    {"ticker": "XLF", "label": "Financials", "group": "SECTORS", "tradable": True},
    {"ticker": "XLE", "label": "Energy", "group": "SECTORS", "tradable": True},
    {"ticker": "IEF", "label": "7-10Y Treasuries", "group": "BONDS", "tradable": True},
    {"ticker": "LQD", "label": "IG credit", "group": "BONDS", "tradable": True},
    {"ticker": "SHY", "label": "1-3Y Treasuries", "group": "BONDS", "tradable": True},
    {"ticker": "TLT", "label": "20Y+ Treasuries", "group": "BONDS", "tradable": True},
    {"ticker": "HYG", "label": "High yield", "group": "BONDS", "tradable": True},
    {"ticker": "USO", "label": "Oil", "group": "COMMODITIES", "tradable": True},
    {"ticker": "SLV", "label": "Silver", "group": "COMMODITIES", "tradable": True},
    {"ticker": "DBC", "label": "Broad commodities", "group": "COMMODITIES", "tradable": True},
    {"ticker": "GLD", "label": "Gold", "group": "COMMODITIES", "tradable": True},
    {"ticker": "UUP", "label": "US dollar", "group": "FX / CRYPTO", "tradable": True},
    {"ticker": "BTC-USD", "label": "Bitcoin (Signal)", "group": "FX / CRYPTO", "tradable": False},
]


def get_gbp_usd_rate() -> float:
    try:
        df = yf.download("GBPUSD=X", period="5d", interval="1d", progress=False, auto_adjust=False)
        if df is not None and not df.empty:
            s = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
            rate = float(s.dropna().iloc[-1])
            if 0.8 <= rate <= 2.2:
                return round(rate, 4)
    except Exception:
        pass
    return 1.293


def load_state() -> dict:
    default = {"updated_at": None, "held_etfs": [], "last_orders": [], "group_scores": {}}
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                default.update(data)
        except Exception:
            pass
    return default


def save_state(state: dict):
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=4)


def post_discord(username: str, content: str):
    if not DISCORD_WEBHOOK_URL:
        print(content)
        return
    for i in range(0, len(content), 1900):
        try:
            r = requests.post(
                DISCORD_WEBHOOK_URL,
                json={"username": username, "content": content[i : i + 1900]},
                timeout=12,
            )
            if r.status_code >= 300:
                print(f"Discord HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            print(f"Discord warning: {e!r}")


def _extract_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1)
        elif ticker in df.columns.get_level_values(0):
            df = df.xs(ticker, axis=1, level=0)
        else:
            df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    if "Close" not in cols:
        return pd.DataFrame()
    if "Volume" not in cols:
        df["Volume"] = 1.0
        cols.append("Volume")
    return df[cols].dropna(subset=["Close"])


def _fetch_ticker_history(ticker: str) -> pd.DataFrame:
    try:
        tk = yf.Ticker(ticker)
        df = tk.history(period="3mo", interval="1d", auto_adjust=False)
        clean = _extract_ohlcv(df, ticker)
        if len(clean) >= 6:
            return clean
    except Exception:
        pass
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(ticker)}?range=3mo&interval=1d"
        r = requests.get(url, headers=UA, timeout=10)
        if r.status_code == 200:
            res = r.json().get("chart", {}).get("result") or []
            if res:
                q = (res[0].get("indicators", {}).get("quote") or [{}])[0]
                df = pd.DataFrame(
                    {
                        "Open": q.get("open"),
                        "High": q.get("high"),
                        "Low": q.get("low"),
                        "Close": q.get("close"),
                        "Volume": q.get("volume"),
                    }
                ).dropna(subset=["Close"])
                if len(df) >= 6:
                    return df
    except Exception:
        pass
    return pd.DataFrame()


def compute_universe_flows() -> tuple[list[dict], dict[str, dict]]:
    tickers = [x["ticker"] for x in UNIVERSE]
    raw = None
    try:
        raw = yf.download(
            tickers,
            period="3mo",
            interval="1d",
            group_by="ticker",
            progress=False,
            auto_adjust=False,
            threads=False,
        )
    except Exception as e:
        print(f"Bulk yf.download warning: {e!r}")

    history_map: dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = _extract_ohlcv(raw, t) if raw is not None else pd.DataFrame()
        if len(df) < 6:
            df = _fetch_ticker_history(t)
        if len(df) >= 6:
            history_map[t] = df

    print(f"Loaded price history for {len(history_map)}/{len(tickers)} symbols.")
    if not history_map:
        return [], {}

    spy_df = history_map["SPY"] if "SPY" in history_map else next(iter(history_map.values()))
    spy_close = spy_df["Close"].astype(float).reset_index(drop=True)

    rows = []
    for item in UNIVERSE:
        t = item["ticker"]
        df = history_map.get(t)
        if df is None or len(df) < 6:
            continue
        close = df["Close"].astype(float).reset_index(drop=True)
        high = df["High"].astype(float).reset_index(drop=True) if "High" in df else close
        low = df["Low"].astype(float).reset_index(drop=True) if "Low" in df else close
        vol = df["Volume"].fillna(1.0).astype(float).reset_index(drop=True)

        ret_1d = float((close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0) if len(close) >= 2 else 0.0
        lookback_5 = min(5, len(close) - 1)
        ret_5d = float((close.iloc[-1] / close.iloc[-1 - lookback_5] - 1.0) * 100.0) if lookback_5 >= 1 else 0.0
        lookback_20 = min(20, len(close) - 1)
        ret_20d = float((close.iloc[-1] / close.iloc[-1 - lookback_20] - 1.0) * 100.0) if lookback_20 >= 1 else 0.0

        spy_lb = min(5, len(spy_close) - 1)
        spy_5d = float((spy_close.iloc[-1] / spy_close.iloc[-1 - spy_lb] - 1.0) * 100.0) if spy_lb >= 1 else 0.0
        rel_5d_vs_spy = round(ret_5d - spy_5d, 2)

        hl_range = (high - low).replace(0.0, np.nan)
        mfm = ((close - low) - (high - close)) / hl_range
        mfv = mfm.fillna(0.0) * vol
        vol_20_sum = float(vol.tail(20).sum())
        cmf_20 = float(mfv.tail(20).sum() / vol_20_sum) if vol_20_sum > 0 else 0.0

        min_len = min(len(close), len(spy_close))
        rs_score = 100.0
        rs_mom = 100.0
        if min_len >= 6 and float(spy_close.iloc[-1]) > 0:
            c_sub = close.iloc[-min_len:].reset_index(drop=True)
            s_sub = spy_close.iloc[-min_len:].reset_index(drop=True)
            rs_series = (c_sub / s_sub.replace(0.0, np.nan)).dropna() * 100.0
            if len(rs_series) >= 5 and float(rs_series.iloc[-1]) > 0:
                base_idx = -min(10, len(rs_series))
                ago_idx = -min(5, len(rs_series))
                rs_base = float(rs_series.iloc[base_idx])
                rs_5d_ago = float(rs_series.iloc[ago_idx])
                rs_score = round((float(rs_series.iloc[-1]) / rs_base) * 100.0, 2) if rs_base > 0 else 100.0
                rs_mom = round((float(rs_series.iloc[-1]) / rs_5d_ago) * 100.0, 2) if rs_5d_ago > 0 else 100.0

        if rs_score >= 100.0 and rs_mom >= 100.0:
            quadrant = "LEADING"
        elif rs_score < 100.0 and rs_mom >= 100.0:
            quadrant = "IMPROVING"
        elif rs_score >= 100.0 and rs_mom < 100.0:
            quadrant = "WEAKENING"
        else:
            quadrant = "LAGGING"

        raw_flow = (
            cmf_20 * 1.35
            + float(np.clip(ret_1d / 3.0, -0.5, 0.5)) * 0.45
            + float(np.clip(rel_5d_vs_spy / 6.0, -0.5, 0.5)) * 0.40
            + float(np.clip((rs_mom - 100.0) / 5.0, -0.4, 0.4)) * 0.30
        )
        flow_score = round(float(np.clip(raw_flow, -2.5, 2.5)), 2)
        rows.append(
            {
                "ticker": t,
                "label": item["label"],
                "group": item["group"],
                "tradable": item["tradable"],
                "flow_score": flow_score,
                "ret_1d": round(ret_1d, 2),
                "ret_5d": round(ret_5d, 2),
                "ret_20d": round(ret_20d, 2),
                "rel_5d_vs_spy": rel_5d_vs_spy,
                "cmf_20": round(cmf_20, 3),
                "rs_score": rs_score,
                "rs_mom": rs_mom,
                "quadrant": quadrant,
            }
        )

    rows.sort(key=lambda r: r["flow_score"], reverse=True)
    group_summary = {}
    for g in ["INDICES", "SECTORS", "BONDS", "COMMODITIES", "FX / CRYPTO"]:
        g_rows = [r for r in rows if r["group"] == g]
        avg_score = round(float(np.mean([r["flow_score"] for r in g_rows])), 2) if g_rows else 0.0
        status = "net inflow" if avg_score >= 0.15 else ("net outflow" if avg_score <= -0.15 else "neutral")
        group_summary[g] = {"score": avg_score, "status": status}
    return rows, group_summary


def fetch_news_and_events() -> tuple[list[str], list[str]]:
    headlines = []
    events = []
    for q in ["ETF inflows outflows market makers sector rotation", "Federal Reserve inflation jobs economic calendar"]:
        try:
            url = f"https://news.google.com/rss/search?q={requests.utils.quote(q)}&hl=en-US&gl=US&ceid=US:en"
            xml = requests.get(url, headers=UA, timeout=8).text
            titles = re.findall(r"<title><!\\[CDATA\\[(.*?)\\]\\]></title>|<title>(.*?)</title>", xml)
            for cdata, plain in titles[1:6]:
                t = (cdata or plain or "").strip()
                if t and "Google News" not in t and t not in headlines:
                    headlines.append(t)
        except Exception:
            pass
    if FINNHUB_API_KEY:
        try:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            end_dt = (datetime.now(timezone.utc) + timedelta(days=7)).strftime("%Y-%m-%d")
            r = requests.get(
                "https://finnhub.io/api/v1/calendar/economic",
                params={"from": today, "to": end_dt, "token": FINNHUB_API_KEY},
                timeout=8,
            )
            if r.status_code == 200:
                for ev in r.json().get("economicCalendar", [])[:8]:
                    if ev.get("event"):
                        events.append(f"[{ev.get('country', '')} | {ev.get('impact', '')}] {ev.get('event')} ({ev.get('time', '')})")
        except Exception:
            pass
    if not events:
        try:
            xml = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.xml", headers=UA, timeout=8).text
            for raw_ev in re.findall(r"<event>(.*?)</event>", xml, flags=re.DOTALL)[:12]:
                imp_m = re.search(r"<impact><!\\[CDATA\\[(.*?)\\]\\]></impact>", raw_ev)
                if (imp_m.group(1) if imp_m else "").strip() in ("High", "Medium"):
                    cty_m = re.search(r"<country><!\\[CDATA\\[(.*?)\\]\\]></country>", raw_ev)
                    ttl_m = re.search(r"<title><!\\[CDATA\\[(.*?)\\]\\]></title>", raw_ev)
                    dt_m = re.search(r"<date><!\\[CDATA\\[(.*?)\\]\\]></date>", raw_ev)
                    ttl = (ttl_m.group(1) if ttl_m else "").strip()
                    if ttl:
                        events.append(
                            f"[{(cty_m.group(1) if cty_m else '').strip()} {(imp_m.group(1) if imp_m else '').strip()}] "
                            f"{ttl} ({(dt_m.group(1) if dt_m else '').strip()})"
                        )
        except Exception:
            pass
    return headlines[:6], events[:6]


def _call_ai(prompt: str, max_tokens: int = 300) -> str:
    if GROQ_API_KEY:
        try:
            from groq import Groq

            client = Groq(api_key=GROQ_API_KEY)
            seen = set()
            for model_id in GROQ_FREE_MODELS:
                if not model_id or model_id in seen:
                    continue
                seen.add(model_id)
                try:
                    out = client.chat.completions.create(
                        model=model_id,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.25,
                        max_tokens=max_tokens,
                    )
                    txt = (out.choices[0].message.content or "").strip()
                    if txt:
                        return txt
                except Exception:
                    pass
        except Exception:
            pass
    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai

            genai.configure(api_key=GEMINI_API_KEY)
            txt = (genai.GenerativeModel(GEMINI_MODEL).generate_content(prompt).text or "").strip()
            if txt:
                return txt
        except Exception:
            pass
    return ""


def _connect_alpaca() -> TradingClient | None:
    if not (ALPACA_API_KEY and ALPACA_SECRET_KEY):
        print("ALPACA_API_KEY / ALPACA_SECRET_KEY not set; planning trades only.")
        return None
    for use_paper in ([ALPACA_PAPER, not ALPACA_PAPER]):
        try:
            client = TradingClient(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=use_paper)
            _ = client.get_clock()
            print(f"Connected to Alpaca ({'paper' if use_paper else 'live'}).")
            return client
        except Exception as e:
            print(f"Alpaca auth check ({'paper' if use_paper else 'live'}) failed: {e}")
    return None


def execute_alpaca_rotation(rows: list[dict], fx_rate: float) -> tuple[list[str], list[str], float, bool]:
    budget_gbp = ACCOUNT_VALUE_GBP * MAX_ALLOCATION_PCT
    budget_usd = round(budget_gbp * fx_rate, 2)
    tradable_rows = [r for r in rows if r.get("tradable")]
    picks = [r for r in tradable_rows[:TOP_N_ROTATE] if r["flow_score"] >= MIN_FLOW_SCORE_ENTER]
    if not picks and tradable_rows:
        picks = [tradable_rows[0]]

    target_symbols = [p["ticker"] for p in picks]
    per_pos_usd = round(budget_usd / max(len(target_symbols), 1), 2)
    orders_log = []
    is_open = False

    client = _connect_alpaca()
    if client is None:
        for sym in target_symbols:
            orders_log.append(f"PLAN BUY ${per_pos_usd:.2f} {sym} (auth pending)")
        return target_symbols, orders_log, budget_usd, is_open

    try:
        clock = client.get_clock()
        is_open = bool(getattr(clock, "is_open", False))
    except Exception as e:
        print(f"Alpaca clock warning: {e!r}")

    can_submit = EXECUTE_ALPACA_TRADES and (is_open or QUEUE_WHEN_CLOSED)
    print(
        f"Alpaca market is_open={is_open} | queue_when_closed={QUEUE_WHEN_CLOSED} "
        f"| budget_usd=${budget_usd:.2f} | per_pos=${per_pos_usd:.2f}"
    )

    current_positions = {}
    try:
        for pos in client.get_all_positions():
            current_positions[str(pos.symbol).upper()] = float(pos.qty)
    except Exception as e:
        print(f"Alpaca positions fetch warning: {e!r}")

    for sym, qty in current_positions.items():
        if sym not in target_symbols and qty > 0:
            if can_submit:
                try:
                    if is_open:
                        client.close_position(sym)
                        orders_log.append(f"SELL/CLOSE {sym} ({qty:g} sh)")
                    else:
                        sell_req = MarketOrderRequest(
                            symbol=sym,
                            qty=qty,
                            side=OrderSide.SELL,
                            time_in_force=TimeInForce.DAY,
                        )
                        client.submit_order(order_data=sell_req)
                        orders_log.append(f"QUEUED SELL {qty:g} sh {sym} (at open)")
                except Exception as e:
                    orders_log.append(f"ERR sell {sym}: {e}")
            else:
                orders_log.append(f"PLAN SELL {qty:g} sh {sym} (market_open={is_open})")

    for sym in target_symbols:
        if sym in current_positions and current_positions[sym] > 0:
            orders_log.append(f"HOLD {sym} ({current_positions[sym]:g} sh)")
            continue
        if per_pos_usd < MIN_ORDER_USD:
            orders_log.append(f"SKIP {sym} (${per_pos_usd:.2f} < ${MIN_ORDER_USD:.2f} min)")
            continue
        if can_submit:
            try:
                req = MarketOrderRequest(
                    symbol=sym,
                    notional=per_pos_usd,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                )
                client.submit_order(order_data=req)
                tag = "BUY" if is_open else "QUEUED BUY (at open)"
                orders_log.append(f"{tag} ${per_pos_usd:.2f} {sym}")
            except Exception as e:
                orders_log.append(f"ERR buy {sym}: {e}")
        else:
            orders_log.append(f"PLAN BUY ${per_pos_usd:.2f} {sym} (market_open={is_open})")

    return target_symbols, orders_log, budget_usd, is_open


def run_alpaca_rotation():
    state = load_state()
    fx_rate = get_gbp_usd_rate()
    rows, groups = compute_universe_flows()
    if not rows:
        print("No flow data computed.")
        return
    headlines, events = fetch_news_and_events()
    target_symbols, orders_log, budget_usd, is_open = execute_alpaca_rotation(rows, fx_rate)
    ai_note = _call_ai(
        f"You are an ETF flow & rotation analyst for a £1,000 account (~${budget_usd} USD budget at {fx_rate} GBP/USD).\n"
        f"Groups: {json.dumps(groups)}\nTop Flows: {json.dumps(rows[:5])}\nBottom Flows: {json.dumps(rows[-3:])}\n"
        f"Target ETFs: {target_symbols}\nEvents: {events[:3]}\nHeadlines: {headlines[:3]}\n"
        "Write 3 concise sentences on money flow rotation, target ETFs, and macro event risk.",
        max_tokens=220,
    )
    if not ai_note:
        ai_note = (
            f"Rotating £{ACCOUNT_VALUE_GBP:.0f} (~${budget_usd:.0f}) into top flow leaders: "
            f"{', '.join(target_symbols)}."
        )

    state["held_etfs"] = target_symbols
    state["last_orders"] = orders_log
    state["group_scores"] = groups
    save_state(state)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    g_line = " | ".join(f"**{g}:** `{v['score']:+.2f}` *({v['status']})*" for g, v in groups.items())
    top_lines = "\n".join(
        f"  🟢 `{r['ticker']:7s}` ({r['label']}) — Flow `{r['flow_score']:+.2f}` | 5D `{r['ret_5d']:+.2f}%` | CMF20 `{r['cmf_20']:+.2f}` | *{r['quadrant']}*"
        for r in rows[:5]
    )
    ord_lines = "\n".join(f"  • {o}" for o in orders_log) or "  • No order actions"
    ev_lines = "\n".join(f"  • {e}" for e in events[:3]) or "  • None"
    msg = (
        f"🇺🇸 **Alpaca ETF Rotation Bot (£{ACCOUNT_VALUE_GBP:.0f} -> ${budget_usd:.0f} @ {fx_rate} | Open={is_open})** (`{now_str}`)\n"
        f"{g_line}\n\n"
        f"**📈 Top Flow Leaders:**\n{top_lines}\n\n"
        f"**⚙️ Alpaca Order Plan:**\n{ord_lines}\n\n"
        f"**🤖 AI View:** {ai_note}\n\n"
        f"**🗓️ Upcoming Events:**\n{ev_lines}"
    )
    post_discord("Alpaca ETF Rotation Bot", msg)


if __name__ == "__main__":
    run_alpaca_rotation()
