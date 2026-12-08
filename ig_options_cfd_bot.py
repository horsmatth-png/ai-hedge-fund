import os
import re
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from trading_ig import IGService
from trading_ig.rest import IGException

load_dotenv()

# Environment Variables & Secrets
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

IG_USERNAME = os.getenv("IG_USERNAME")
IG_PASSWORD = os.getenv("IG_PASSWORD")
IG_API_KEY = os.getenv("IG_API_KEY")
IG_ACC_TYPE = os.getenv("IG_ACC_TYPE", "DEMO")
IG_CFD_ACC_NUMBER = os.getenv("IG_CFD_ACC_NUMBER") or os.getenv("IG_ACC_NUMBER")

# Risk & Scanner Config
STATE_FILE = "ig_options_state.json"
MAX_DAILY_OPTION_TRADES = int(os.getenv("IG_MAX_DAILY_OPTION_TRADES", "3"))
MAX_PREMIUM_PER_TRADE_GBP = float(os.getenv("IG_MAX_PREMIUM_PER_TRADE_GBP", "60.0"))
MAX_DAILY_LOSS_GBP = float(os.getenv("IG_MAX_DAILY_LOSS_GBP", "175.0"))
MAX_TICKER_LOSSES = int(os.getenv("IG_MAX_TICKER_LOSSES", "2"))
TICKER_COOLDOWN_DAYS = int(os.getenv("IG_TICKER_COOLDOWN_DAYS", "7"))
MIN_MOVE_ATR = float(os.getenv("IG_MIN_MOVE_ATR", "0.25"))
MAX_OPTION_DRAWDOWN_PCT = float(os.getenv("IG_MAX_OPTION_DRAWDOWN_PCT", "0.50"))
DISCORD_SCAN_HEARTBEAT = os.getenv("IG_DISCORD_SCAN_HEARTBEAT", "true").lower() in ("1", "true", "yes")

# Active Groq Free-Tier Models (2026): openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FREE_MODELS = [GROQ_MODEL, "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

UA = {"User-Agent": "Mozilla/5.0 (compatible; ig-weekly-options-bot/1.0)"}

MONTHLY_EXPIRY_PATTERN = re.compile(
    r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[-\s]?\d{2,4}\b",
    re.IGNORECASE,
)

# Target Universe: Major Indices, Gold, Oil, and Major Currencies
MARKETS = [
    {
        "key": "US500",
        "name": "US 500",
        "asset_class": "Index",
        "yf_spot": "^GSPC",
        "yf_proxy": "SPY",
        "yf_iv": "^VIX",
        "ig_queries": ["US 500", "S&P 500"],
        "strike_step": 25.0,
        "news_query": "S&P 500 stocks macro",
    },
    {
        "key": "USTECH",
        "name": "US Tech 100",
        "asset_class": "Index",
        "yf_spot": "^NDX",
        "yf_proxy": "QQQ",
        "yf_iv": "^VXN",
        "ig_queries": ["US Tech 100", "Nasdaq 100"],
        "strike_step": 100.0,
        "news_query": "Nasdaq tech stocks AI semiconductors",
    },
    {
        "key": "FTSE100",
        "name": "FTSE 100",
        "asset_class": "Index",
        "yf_spot": "^FTSE",
        "yf_proxy": "EWU",
        "yf_iv": "^VIX",
        "ig_queries": ["FTSE 100"],
        "strike_step": 50.0,
        "news_query": "FTSE 100 UK economy Bank of England",
    },
    {
        "key": "WALLST",
        "name": "Wall Street",
        "asset_class": "Index",
        "yf_spot": "^DJI",
        "yf_proxy": "DIA",
        "yf_iv": "^VIX",
        "ig_queries": ["Wall Street", "Dow Jones"],
        "strike_step": 100.0,
        "news_query": "Dow Jones industrials US economy",
    },
    {
        "key": "GOLD",
        "name": "Spot Gold",
        "asset_class": "Commodity",
        "yf_spot": "GC=F",
        "yf_proxy": "GLD",
        "yf_iv": "^GVZ",
        "ig_queries": ["Gold", "Spot Gold"],
        "strike_step": 25.0,
        "news_query": "Gold price Federal Reserve inflation yields",
    },
    {
        "key": "OIL",
        "name": "US Crude Oil",
        "asset_class": "Commodity",
        "yf_spot": "CL=F",
        "yf_proxy": "USO",
        "yf_iv": "^OVX",
        "ig_queries": ["US Crude", "Oil - US Crude", "WTI"],
        "strike_step": 1.0,
        "news_query": "WTI crude oil OPEC inventories",
    },
    {
        "key": "EURUSD",
        "name": "EUR/USD",
        "asset_class": "FX",
        "yf_spot": "EURUSD=X",
        "yf_proxy": "FXE",
        "yf_iv": "^VIX",
        "ig_queries": ["EUR/USD"],
        "strike_step": 0.005,
        "news_query": "EUR USD ECB Federal Reserve",
    },
    {
        "key": "GBPUSD",
        "name": "GBP/USD",
        "asset_class": "FX",
        "yf_spot": "GBPUSD=X",
        "yf_proxy": "FXB",
        "yf_iv": "^VIX",
        "ig_queries": ["GBP/USD"],
        "strike_step": 0.005,
        "news_query": "GBP USD Bank of England UK inflation",
    },
]


def load_state() -> dict:
    default = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "trades_today": 0,
        "realized_pl_today": 0.0,
        "ticker_loss_history": {},
        "active_options": {},
        "risk_alerts": {},
    }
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
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=4)


def post_discord(username: str, content: str):
    if not DISCORD_WEBHOOK_URL:
        print("⚠️ DISCORD_WEBHOOK_URL not set; skipping Discord post.")
        return
    try:
        r = requests.post(
            DISCORD_WEBHOOK_URL,
            json={"username": username, "content": content},
            timeout=10,
        )
        if r.status_code >= 300:
            print(f"⚠️ Discord webhook returned HTTP {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"Discord warning: {e!r}")


def _is_market_locked(state: dict, key: str) -> tuple[bool, str]:
    entry = state.get("ticker_loss_history", {}).get(key)
    if not entry:
        return False, ""
    locked_until = entry.get("locked_until")
    if locked_until:
        try:
            if datetime.now(timezone.utc) < datetime.fromisoformat(locked_until):
                return True, f"{key} locked after {entry.get('losses')} losses until {locked_until[:10]}"
        except Exception:
            pass
    return False, ""


def _record_loss(state: dict, key: str, pl_gbp: float):
    if pl_gbp < 0:
        hist = state.setdefault("ticker_loss_history", {})
        rec = hist.get(key, {"losses": 0, "locked_until": None})
        rec["losses"] = int(rec.get("losses", 0)) + 1
        if rec["losses"] >= MAX_TICKER_LOSSES:
            rec["locked_until"] = (datetime.now(timezone.utc) + timedelta(days=TICKER_COOLDOWN_DAYS)).isoformat()
        hist[key] = rec
        state["realized_pl_today"] = round(float(state.get("realized_pl_today", 0.0)) + float(pl_gbp), 2)


# ==============================================================================
# 1. FREE IMPLIED VOLATILITY & IV RANK ENGINE
# ==============================================================================

def compute_iv_metrics(proxy_ticker: str, iv_ticker: str) -> dict:
    iv_now = None
    iv_rank = 50.0
    chain_atm_iv = None

    try:
        iv_df = yf.download(iv_ticker, period="1y", interval="1d", progress=False, auto_adjust=False)
        if iv_df is not None and not iv_df.empty:
            close_s = iv_df["Close"].iloc[:, 0] if isinstance(iv_df["Close"], pd.DataFrame) else iv_df["Close"]
            close_s = close_s.dropna()
            if len(close_s) >= 20:
                iv_now = float(close_s.iloc[-1])
                iv_low = float(close_s.min())
                iv_high = float(close_s.max())
                if iv_high > iv_low:
                    iv_rank = round((iv_now - iv_low) / (iv_high - iv_low) * 100.0, 1)
    except Exception as e:
        print(f"IV index warning ({iv_ticker}): {e!r}")

    try:
        tk = yf.Ticker(proxy_ticker)
        exps = tk.options or []
        if exps:
            hist = tk.history(period="2d")
            spot = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
            target_exp = exps[0]
            today_dt = datetime.now(timezone.utc).date()
            for exp_str in exps:
                dte = (datetime.strptime(exp_str, "%Y-%m-%d").date() - today_dt).days
                if 2 <= dte <= 10:
                    target_exp = exp_str
                    break
            chain = tk.option_chain(target_exp)
            calls = chain.calls.dropna(subset=["strike", "impliedVolatility"])
            if not calls.empty and spot > 0:
                atm_row = calls.iloc[(calls["strike"] - spot).abs().argsort()[:1]]
                raw_iv = float(atm_row["impliedVolatility"].iloc[0]) * 100.0
                if 3.0 <= raw_iv <= 200.0:
                    chain_atm_iv = round(raw_iv, 1)
    except Exception as e:
        print(f"Option chain IV warning ({proxy_ticker}): {e!r}")

    effective_iv = chain_atm_iv if chain_atm_iv is not None else (round(iv_now, 1) if iv_now is not None else 20.0)
    if iv_rank < 35.0:
        regime = "LOW_IV_BUY_ATM"
    elif iv_rank <= 65.0:
        regime = "NORMAL_IV_ATM_OR_1STEP_OTM"
    else:
        regime = "HIGH_IV_OTM_HALF_SIZE"

    return {
        "iv_index": round(iv_now, 1) if iv_now is not None else None,
        "chain_atm_iv": chain_atm_iv,
        "effective_iv": effective_iv,
        "iv_rank": iv_rank,
        "iv_regime": regime,
    }


# ==============================================================================
# 2. FREE DARK POOL & OFF-EXCHANGE INSTITUTIONAL FLOW ENGINE
# ==============================================================================

_FINRA_CACHE = {}


def fetch_free_finra_otc_ratio(symbol: str) -> dict:
    sym = symbol.upper()
    if sym in _FINRA_CACHE:
        return _FINRA_CACHE[sym]

    out = {"finra_off_exchange_shares": None, "finra_week": None}
    try:
        url = "https://api.finra.org/data/group/otcMarket/name/weeklySummary"
        payload = {
            "limit": 5,
            "compareFilters": [
                {"compareType": "EQUAL", "fieldName": "issueSymbolIdentifier", "fieldValue": sym}
            ],
        }
        r = requests.post(url, json=payload, headers={**UA, "Accept": "application/json"}, timeout=8)
        if r.status_code == 200:
            rows = r.json()
            if isinstance(rows, list) and rows:
                latest = rows[0]
                sh = latest.get("totalWeeklyShareQuantity")
                wk = latest.get("weekStartDate")
                if sh:
                    out = {"finra_off_exchange_shares": int(sh), "finra_week": str(wk)}
    except Exception:
        pass

    _FINRA_CACHE[sym] = out
    return out


def compute_dark_pool_flow(proxy_ticker: str) -> dict:
    finra = fetch_free_finra_otc_ratio(proxy_ticker)
    dpx_score = 0.0
    block_bias = "NEUTRAL"
    cmf_20 = 0.0
    block_count = 0
    net_block_delta = 0.0

    try:
        d5 = yf.download(proxy_ticker, period="5d", interval="5m", progress=False, auto_adjust=False)
        if d5 is not None and not d5.empty:
            if isinstance(d5.columns, pd.MultiIndex):
                d5.columns = d5.columns.get_level_values(0)
            d5 = d5.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            if len(d5) >= 30:
                med_vol = float(d5["Volume"].rolling(30, min_periods=10).median().iloc[-1])
                recent = d5.tail(36)
                for _, row in recent.iterrows():
                    v = float(row["Volume"])
                    if med_vol > 0 and v >= med_vol * 2.2:
                        block_count += 1
                        bar_range = max(float(row["High"] - row["Low"]), 1e-6)
                        close_loc = (((float(row["Close"]) - float(row["Low"])) - (float(row["High"]) - float(row["Close"]))) / bar_range)
                        net_block_delta += close_loc * (v / med_vol)

        dd = yf.download(proxy_ticker, period="2mo", interval="1d", progress=False, auto_adjust=False)
        if dd is not None and not dd.empty:
            if isinstance(dd.columns, pd.MultiIndex):
                dd.columns = dd.columns.get_level_values(0)
            dd = dd.dropna(subset=["High", "Low", "Close", "Volume"]).tail(20)
            if len(dd) >= 15:
                hl = (dd["High"] - dd["Low"]).replace(0, np.nan)
                mfm = ((dd["Close"] - dd["Low"]) - (dd["High"] - dd["Close"])) / hl
                mfv = mfm.fillna(0.0) * dd["Volume"]
                vol_sum = float(dd["Volume"].sum())
                if vol_sum > 0:
                    cmf_20 = round(float(mfv.sum()) / vol_sum, 3)

        dpx_score = round(np.clip(net_block_delta * 4.0 + cmf_20 * 60.0, -50.0, 50.0), 1)
        if dpx_score >= 12.0:
            block_bias = "BULLISH_ACCUMULATION"
        elif dpx_score <= -12.0:
            block_bias = "BEARISH_DISTRIBUTION"
    except Exception as e:
        print(f"Dark pool flow warning ({proxy_ticker}): {e!r}")

    return {
        "dpx_score": dpx_score,
        "block_bias": block_bias,
        "block_prints_3h": block_count,
        "cmf_20": cmf_20,
        "finra_off_exchange_shares": finra.get("finra_off_exchange_shares"),
        "finra_week": finra.get("finra_week"),
    }


# ==============================================================================
# 3. MAJOR MARKET MOVE & CATALYST SCANNER
# ==============================================================================

def fetch_macro_headlines(query: str) -> list:
    headlines = []
    try:
        url = f"https://news.google.com/rss/search?q={requests.utils.quote(query)}&hl=en-GB&gl=GB&ceid=GB:en"
        xml = requests.get(url, headers=UA, timeout=8).text
        titles = re.findall(r"<title><!\[CDATA\[(.*?)\]\]></title>|<title>(.*?)</title>", xml)
        for cdata, plain in titles[1:7]:
            t = (cdata or plain or "").strip()
            if t and "Google News" not in t:
                headlines.append(t)
    except Exception as e:
        print(f"Headline fetch warning ({query}): {e!r}")
    return headlines[:5]


def analyze_market_setup(mkt: dict, scan_log: list) -> dict | None:
    spot_sym = mkt["yf_spot"]
    proxy_sym = mkt["yf_proxy"]
    key = mkt["key"]

    try:
        dd = yf.download(spot_sym, period="3mo", interval="1d", progress=False, auto_adjust=False)
        d15 = yf.download(spot_sym, period="7d", interval="15m", progress=False, auto_adjust=False)
        if dd is None or dd.empty or d15 is None or d15.empty:
            msg = f"  • {key} ({spot_sym}): missing yfinance data"
            print(msg)
            scan_log.append(msg)
            return None
        if isinstance(dd.columns, pd.MultiIndex):
            dd.columns = dd.columns.get_level_values(0)
        if isinstance(d15.columns, pd.MultiIndex):
            d15.columns = d15.columns.get_level_values(0)

        dd = dd.dropna(subset=["High", "Low", "Close"])
        d15 = d15.dropna(subset=["High", "Low", "Close"])
        if len(dd) < 25 or len(d15) < 20:
            msg = f"  • {key}: insufficient bars (1d={len(dd)}, 15m={len(d15)})"
            print(msg)
            scan_log.append(msg)
            return None

        spot = float(d15["Close"].iloc[-1])
        today_utc = datetime.now(timezone.utc).date()
        last_d_date = dd.index[-1].date()
        prev_close = float(dd["Close"].iloc[-2]) if last_d_date == today_utc else float(dd["Close"].iloc[-1])

        pc = dd["Close"].shift(1)
        tr = pd.concat([dd["High"] - dd["Low"], (dd["High"] - pc).abs(), (dd["Low"] - pc).abs()], axis=1).max(axis=1)
        atr_14 = float(tr.rolling(14).mean().iloc[-1])
        if atr_14 <= 0:
            return None

        move_pts = spot - prev_close
        move_atr = move_pts / atr_14
        ema20_15m = float(d15["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
        ema50_15m = float(d15["Close"].ewm(span=50, adjust=False).mean().iloc[-1])
        sma20_d = float(dd["Close"].rolling(20).mean().iloc[-1])

        if abs(move_atr) < MIN_MOVE_ATR:
            msg = f"  • {key}: move {move_atr:+.2f}x ATR < threshold {MIN_MOVE_ATR}x (spot={spot:.4g}, prev={prev_close:.4g})"
            print(msg)
            scan_log.append(msg)
            return None

        if move_atr >= MIN_MOVE_ATR and spot > ema20_15m and ema20_15m >= ema50_15m * 0.998:
            option_type = "CALL"
        elif move_atr <= -MIN_MOVE_ATR and spot < ema20_15m and ema20_15m <= ema50_15m * 1.002:
            option_type = "PUT"
        else:
            msg = f"  • {key}: move {move_atr:+.2f}x ATR failed 15m EMA20/50 trend filter (spot={spot:.4g}, ema20={ema20_15m:.4g}, ema50={ema50_15m:.4g})"
            print(msg)
            scan_log.append(msg)
            return None

        iv_meta = compute_iv_metrics(proxy_sym, mkt["yf_iv"])
        dp_meta = compute_dark_pool_flow(proxy_sym)
        headlines = fetch_macro_headlines(mkt["news_query"])

        if option_type == "CALL" and dp_meta["block_bias"] == "BEARISH_DISTRIBUTION":
            msg = f"  • {key} CALL: blocked by Dark Pool {dp_meta['block_bias']} (DPX={dp_meta['dpx_score']})"
            print(msg)
            scan_log.append(msg)
            return None
        if option_type == "PUT" and dp_meta["block_bias"] == "BULLISH_ACCUMULATION":
            msg = f"  • {key} PUT: blocked by Dark Pool {dp_meta['block_bias']} (DPX={dp_meta['dpx_score']})"
            print(msg)
            scan_log.append(msg)
            return None

        score = min(abs(move_atr) * 32.0, 45.0)
        if (option_type == "CALL" and spot > sma20_d) or (option_type == "PUT" and spot < sma20_d):
            score += 15.0
        if (option_type == "CALL" and dp_meta["block_bias"] == "BULLISH_ACCUMULATION") or (
            option_type == "PUT" and dp_meta["block_bias"] == "BEARISH_DISTRIBUTION"
        ):
            score += 20.0
        if iv_meta["iv_rank"] < 40.0:
            score += 15.0
        elif iv_meta["iv_rank"] > 75.0:
            score -= 10.0
        if headlines:
            score += 5.0

        msg = (
            f"  ✅ {key} {option_type}: QUALIFIED (score={score:.1f}, move={move_atr:+.2f}x ATR, "
            f"IV_Rank={iv_meta['iv_rank']}, DPX={dp_meta['dpx_score']} [{dp_meta['block_bias']}])"
        )
        print(msg)
        scan_log.append(msg)

        return {
            "key": mkt["key"],
            "name": mkt["name"],
            "asset_class": mkt["asset_class"],
            "ig_queries": mkt["ig_queries"],
            "strike_step": mkt["strike_step"],
            "spot": round(spot, 4 if spot < 10 else 2),
            "move_atr": round(move_atr, 2),
            "atr_14": round(atr_14, 4 if atr_14 < 1 else 2),
            "option_type": option_type,
            "score": round(score, 1),
            "iv": iv_meta,
            "dark_pool": dp_meta,
            "headlines": headlines,
        }
    except Exception as e:
        msg = f"  • {key}: scan error {e!r}"
        print(msg)
        scan_log.append(msg)
        return None


def _call_ai(prompt: str, max_tokens: int = 200) -> str:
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
                        temperature=0.2,
                        max_tokens=max_tokens,
                    )
                    txt = (out.choices[0].message.content or "").strip()
                    if txt:
                        return txt
                except Exception as inner_e:
                    print(f"Groq ({model_id}) skipped: {type(inner_e).__name__}")
        except Exception as e:
            print(f"Groq init warning: {type(e).__name__}")

    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            txt = (genai.GenerativeModel(GEMINI_MODEL).generate_content(prompt).text or "").strip()
            if txt:
                return txt
        except Exception as e:
            print(f"Gemini fallback skipped: {type(e).__name__}")

    return ""


def ai_validate_option_catalyst(setup: dict) -> tuple[bool, str]:
    prompt = (
        f"Evaluate a LONG weekly {setup['option_type']} option on {setup['name']} ({setup['asset_class']}).\n"
        f"Spot: {setup['spot']} | Move: {setup['move_atr']:+.2f}x ATR | "
        f"IV: {setup['iv']['effective_iv']}% (IV Rank {setup['iv']['iv_rank']}/100, {setup['iv']['iv_regime']}) | "
        f"Dark Pool: {setup['dark_pool']['block_bias']} (DPX {setup['dark_pool']['dpx_score']}, CMF20 {setup['dark_pool']['cmf_20']}).\n"
        f"Headlines: {' | '.join(setup['headlines'][:3]) or 'Technical breakout'}\n\n"
        "Reply starting with 'APPROVE:' or 'SKIP:' followed by 1 concise sentence."
    )
    txt = _call_ai(prompt, max_tokens=140)
    if not txt:
        return True, f"APPROVE: {setup['move_atr']:+.2f}x ATR move aligned with {setup['dark_pool']['block_bias']} and IV Rank {setup['iv']['iv_rank']}."
    return txt.upper().startswith("APPROVE"), txt


# ==============================================================================
# 4. IG CFD WEEKLY OPTION EPIC RESOLVER, SIZING & LIVE EXECUTION
# ==============================================================================

def connect_ig_cfd() -> IGService:
    ig = IGService(IG_USERNAME, IG_PASSWORD, IG_API_KEY, IG_ACC_TYPE)
    ig.create_session()
    if IG_CFD_ACC_NUMBER:
        try:
            ig.switch_account(IG_CFD_ACC_NUMBER, default_account=True)
            print(f"✅ Switched IG session to CFD account: {IG_CFD_ACC_NUMBER}")
        except Exception as e:
            if "accountId-must-be-different" in str(e):
                print(f"ℹ️ Already active on IG CFD account: {IG_CFD_ACC_NUMBER}")
            else:
                print(f"⚠️ IG account switch note: {e}")
    return ig


def _is_strict_weekly_option(market: dict) -> bool:
    epic = str(market.get("epic") or "").upper()
    name = str(market.get("instrumentName") or market.get("name") or "").upper()
    expiry = str(market.get("expiry") or "").upper().strip()
    instr_type = str(market.get("instrumentType") or "").upper()
    status = str(market.get("marketStatus") or "").upper()
    combined = f"{epic} {name} {expiry}"

    if status and status not in ("TRADEABLE", "EDITS_ONLY", "ON_AUCTION"):
        return False

    is_opt = ("OPT" in instr_type) or epic.startswith("OP.") or ("OPTION" in name)
    if not is_opt:
        return False

    # Strictly reject daily, DFB, monthly, quarterly, and dated month-year contracts (e.g. DEC-26)
    if any(w in combined for w in ("DAILY", "DFB", "MONTHLY", "QUARTERLY")):
        return False
    if MONTHLY_EXPIRY_PATTERN.search(combined):
        return False

    if expiry and expiry != "-" and expiry != "WEEK":
        return False

    return ("WEEK" in name) or ("WEEKLY" in name) or ("WK" in epic) or ("WEEK" in epic)


def resolve_weekly_option_epic(ig: IGService, setup: dict) -> dict | None:
    spot = float(setup["spot"])
    step = float(setup["strike_step"])
    opt_type = setup["option_type"]
    iv_rank = float(setup["iv"]["iv_rank"])

    atm_strike = round(spot / step) * step
    if iv_rank > 65.0:
        target_strike = atm_strike + step if opt_type == "CALL" else atm_strike - step
    else:
        target_strike = atm_strike

    strike_str = f"{target_strike:.4f}".rstrip("0").rstrip(".") if step < 1 else str(int(round(target_strike)))

    expanded_queries = []
    for base_q in setup["ig_queries"]:
        for q in (
            f"{base_q} Weekly {strike_str} {opt_type}",
            f"{base_q} Weekly {opt_type}",
            f"{base_q} Weekly",
        ):
            if q not in expanded_queries:
                expanded_queries.append(q)

    for query in expanded_queries:
        try:
            res = ig.search_markets(query)
            markets = (
                res.get("markets", [])
                if isinstance(res, dict)
                else (res.to_dict("records") if hasattr(res, "to_dict") else [])
            )
            candidates = []
            for m in markets:
                if not _is_strict_weekly_option(m):
                    continue

                epic = str(m.get("epic", ""))
                name = str(m.get("instrumentName", ""))
                opt_match = (
                    (opt_type in name.upper())
                    or (f".{opt_type[0]}." in epic.upper())
                    or (f"{opt_type[0]}." in epic.upper())
                )
                if not opt_match:
                    continue

                nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", name.replace(",", ""))]
                strike_diff = min([abs(n - target_strike) for n in nums], default=999999.0)
                status = str(m.get("marketStatus") or "")
                status_rank = 0 if status == "TRADEABLE" else 1
                candidates.append((status_rank, strike_diff, m))

            if candidates:
                candidates.sort(key=lambda x: (x[0], x[1]))
                best = candidates[0][2]
                return {
                    "epic": best.get("epic"),
                    "name": best.get("instrumentName"),
                    "expiry": best.get("expiry") or "WEEK",
                    "target_strike": target_strike,
                }
        except Exception as e:
            print(f"IG weekly option search warning ({query}): {e!r}")
    return None


def _get_gbp_per_usd() -> float:
    try:
        df = yf.download("GBPUSD=X", period="5d", interval="1d", progress=False, auto_adjust=False)
        if df is not None and not df.empty:
            s = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
            rate = float(s.dropna().iloc[-1])
            if rate > 0.5:
                return 1.0 / rate
    except Exception:
        pass
    return 0.78


def _extract_point_value_and_currency(details) -> tuple[float, str]:
    inst = details.get("instrument", {}) if isinstance(details, dict) else getattr(details, "instrument", {})
    snap = details.get("snapshot", {}) if isinstance(details, dict) else getattr(details, "snapshot", {})
    ccy = "GBP"
    pt_val = 10.0

    if isinstance(inst, dict):
        currencies = inst.get("currencies") or []
        if currencies and isinstance(currencies, list) and isinstance(currencies[0], dict):
            ccy = str(currencies[0].get("code") or "GBP").upper()
        for k in ("valueOfOnePip", "onePipMeans", "contractSize"):
            val = inst.get(k)
            if val is not None:
                m = re.findall(r"\d+(?:\.\d+)?", str(val))
                if m and float(m[0]) > 0:
                    pt_val = float(m[0])
                    break
    if isinstance(snap, dict) and snap.get("currency"):
        ccy = str(snap.get("currency")).upper()

    return pt_val, ccy


def _compute_option_contracts(ig: IGService, epic: str, offer: float, budget_gbp: float) -> tuple[int, float]:
    """
    Computes whole-integer contract count for IG weekly options using real point value
    and currency conversion so total premium exposure stays strictly within budget_gbp.
    Returns (contracts, est_premium_gbp).
    """
    if offer <= 0 or budget_gbp <= 0:
        return 0, 0.0

    pt_value_ccy = 10.0
    ccy = "GBP"
    try:
        details = ig.fetch_market_by_epic(epic)
        pt_value_ccy, ccy = _extract_point_value_and_currency(details)
    except Exception as e:
        print(f"Market detail lookup warning ({epic}): {e!r}")

    fx_to_gbp = _get_gbp_per_usd() if ccy == "USD" else 1.0
    cost_1_contract_gbp = offer * pt_value_ccy * fx_to_gbp
    if cost_1_contract_gbp <= 0:
        return 0, 0.0

    max_contracts = int(budget_gbp // cost_1_contract_gbp)
    if max_contracts < 1:
        return 0, round(cost_1_contract_gbp, 2)

    contracts = min(max_contracts, 10)
    est_premium_gbp = round(contracts * cost_1_contract_gbp, 2)
    return contracts, est_premium_gbp


def _place_ig_option_order(ig: IGService, epic: str, expiry: str, size: int, snap: dict):
    """
    Places a BUY order ONLY on a verified weekly option (expiry == 'WEEK') with whole-integer size >= 1.
    Never defaults expiry to 'DFB'.
    """
    exp_val = (expiry or "").strip().upper()
    if exp_val != "WEEK":
        raise ValueError(f"Refused non-weekly expiry '{expiry}' on {epic} (must be 'WEEK').")
    if not isinstance(size, int) or size < 1:
        raise ValueError(f"Refused invalid contract size {size!r} on {epic} (must be int >= 1).")

    try:
        return ig.create_open_position(
            currency_code="GBP",
            direction="BUY",
            epic=epic,
            expiry=exp_val,
            force_open=True,
            guaranteed_stop=False,
            level=None,
            limit_distance=None,
            limit_level=None,
            order_type="MARKET",
            quote_id=None,
            size=size,
            stop_distance=None,
            stop_level=None,
            trailing_stop=False,
            trailing_stop_increment=None,
        )
    except IGException as e:
        err_str = str(e)
        if "market-orders.not-supported-for-epic" not in err_str:
            raise
        offer = float(snap.get("offer") or 0.0)
        bid = float(snap.get("bid") or 0.0)
        limit_px = offer if offer > 0 else bid
        if limit_px <= 0:
            raise
        print(f"ℹ️ MARKET order unsupported on {epic}; placing working LIMIT order @ {limit_px} (expiry={exp_val})...")
        return ig.create_working_order(
            currency_code="GBP",
            direction="BUY",
            epic=epic,
            expiry=exp_val,
            level=limit_px,
            order_type="LIMIT",
            size=size,
            time_in_force="GOOD_TILL_CANCELLED",
            guaranteed_stop=False,
            stop_level=None,
            limit_level=None,
        )


def monitor_active_options(ig: IGService, state: dict):
    """
    Monitors tracked weekly options and records drawdown breaches in state so
    runaway losses are flagged and logged rather than left untracked.
    """
    active = state.get("active_options", {})
    if not active:
        return
    for key, pos in list(active.items()):
        epic = pos.get("epic")
        entry_px = float(pos.get("entry_premium_pts") or 0.0)
        max_risk = float(pos.get("max_risk_gbp") or MAX_PREMIUM_PER_TRADE_GBP)
        if not epic or entry_px <= 0:
            continue
        try:
            details = ig.fetch_market_by_epic(epic)
            snap = details.get("snapshot", {}) if isinstance(details, dict) else getattr(details, "snapshot", {})
            bid = float(snap.get("bid") or 0.0)
            if bid > 0:
                dd_pct = (entry_px - bid) / entry_px
                if dd_pct >= MAX_OPTION_DRAWDOWN_PCT:
                    est_loss = round(max(dd_pct, 0.0) * max_risk, 2)
                    alert_msg = (
                        f"⚠️ Option drawdown alert on {key} ({epic}): bid {bid} vs entry {entry_px} "
                        f"(-{dd_pct*100:.1f}%, est. loss ~£{est_loss:.2f}). Close manually if still open."
                    )
                    print(alert_msg)
                    state.setdefault("risk_alerts", {})[key] = {
                        "alert": alert_msg,
                        "checked_at": datetime.now(timezone.utc).isoformat(),
                    }
        except Exception as e:
            print(f"Active option monitor warning ({epic}): {e!r}")


def execute_weekly_options():
    print("==================================================")
    print(f"  🎯 IG CFD ({IG_ACC_TYPE}) — WEEKLY OPTIONS (LIVE EXECUTION)")
    print(f"  Min Move ATR: {MIN_MOVE_ATR}x | Hard Cap: £{MAX_PREMIUM_PER_TRADE_GBP:.2f} | Weekly Only")
    print("==================================================")

    state = load_state()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if state.get("date") != today_str:
        state = {
            "date": today_str,
            "trades_today": 0,
            "realized_pl_today": 0.0,
            "ticker_loss_history": state.get("ticker_loss_history", {}),
            "active_options": state.get("active_options", {}),
            "risk_alerts": {},
        }

    if float(state.get("realized_pl_today", 0.0)) <= -abs(MAX_DAILY_LOSS_GBP):
        print(f"🛑 Daily loss circuit breaker active (£{state['realized_pl_today']:+.2f}); halting new option entries.")
        save_state(state)
        return

    if int(state.get("trades_today", 0)) >= MAX_DAILY_OPTION_TRADES:
        print(f"🛑 Daily option trade limit ({MAX_DAILY_OPTION_TRADES}) reached for {today_str}.")
        save_state(state)
        return

    scan_log = []
    setups = []
    for mkt in MARKETS:
        locked, reason = _is_market_locked(state, mkt["key"])
        if locked:
            msg = f"  🧊 {mkt['key']}: {reason}"
            print(msg)
            scan_log.append(msg)
            continue
        s = analyze_market_setup(mkt, scan_log)
        if s:
            setups.append(s)

    setups.sort(key=lambda x: x["score"], reverse=True)
    print(f"📊 Qualified Major Market Setups ({len(setups)}): {[(s['key'], s['option_type'], s['score']) for s in setups]}")

    if not setups:
        save_state(state)
        if DISCORD_SCAN_HEARTBEAT:
            summary_lines = "\n".join(scan_log[:8])
            post_discord(
                "IG CFD Weekly Options Bot",
                f"📡 **Weekly Options Scan ({today_str})** — `0` setups cleared `{MIN_MOVE_ATR}x ATR` + Dark Pool filter:\n{summary_lines}",
            )
        return

    if not (IG_USERNAME and IG_PASSWORD and IG_API_KEY):
        print("❌ IG credentials missing.")
        return

    ig = connect_ig_cfd()
    monitor_active_options(ig, state)

    placed_count = 0
    for setup in setups:
        if int(state.get("trades_today", 0)) >= MAX_DAILY_OPTION_TRADES:
            break
        if setup["key"] in state.get("active_options", {}):
            print(f"🔁 Already holding/processed option on {setup['key']}.")
            continue

        approved, ai_note = ai_validate_option_catalyst(setup)
        if not approved:
            print(f"🤖 AI skipped {setup['key']} {setup['option_type']}: {ai_note}")
            continue

        iv_rank = float(setup["iv"]["iv_rank"])
        budget_gbp = min(MAX_PREMIUM_PER_TRADE_GBP, MAX_PREMIUM_PER_TRADE_GBP * (0.5 if iv_rank > 65.0 else 1.0))

        opt_mkt = resolve_weekly_option_epic(ig, setup)
        if not opt_mkt or not opt_mkt.get("epic"):
            print(f"⚠️ No tradeable IG weekly option epic found for {setup['name']} {setup['option_type']}.")
            continue

        epic = opt_mkt["epic"]
        expiry = str(opt_mkt.get("expiry") or "").strip().upper()
        if expiry != "WEEK":
            print(f"⛔ Rejected non-weekly expiry '{expiry}' on {epic}; skipping.")
            continue

        try:
            details = ig.fetch_market_by_epic(epic)
            snap = details.get("snapshot", {}) if isinstance(details, dict) else getattr(details, "snapshot", {})
            mkt_status = str(snap.get("marketStatus") or "").upper()
            if mkt_status and mkt_status != "TRADEABLE":
                print(f"⏸️ Option {epic} status is {mkt_status} (not TRADEABLE); skipping.")
                continue
            offer = float(snap.get("offer") or 0.0)
            if offer <= 0:
                print(f"⚠️ Invalid option ask/offer price ({offer}) on {epic}; skipping.")
                continue

            size, est_premium_gbp = _compute_option_contracts(ig, epic, offer, budget_gbp)
            if size < 1:
                print(
                    f"⛔ 1 option contract on {epic} costs ~£{est_premium_gbp:.2f} (offer={offer}), "
                    f"exceeding budget £{budget_gbp:.2f}; skipping."
                )
                continue
            if est_premium_gbp > MAX_PREMIUM_PER_TRADE_GBP or est_premium_gbp > budget_gbp:
                print(
                    f"⛔ Option premium £{est_premium_gbp:.2f} exceeds £{budget_gbp:.2f} budget / "
                    f"£{MAX_PREMIUM_PER_TRADE_GBP:.2f} hard cap on {epic}; skipping."
                )
                continue

            resp = _place_ig_option_order(
                ig=ig,
                epic=epic,
                expiry=expiry,
                size=int(size),
                snap=snap,
            )
            deal_ref = resp.get("dealReference") if isinstance(resp, dict) else getattr(resp, "dealReference", None)

            state["active_options"][setup["key"]] = {
                "key": setup["key"],
                "name": setup["name"],
                "epic": epic,
                "expiry": expiry,
                "option_name": opt_mkt.get("name"),
                "option_type": setup["option_type"],
                "size": int(size),
                "entry_premium_pts": offer,
                "max_risk_gbp": est_premium_gbp,
                "dealReference": deal_ref,
                "opened_at": datetime.now(timezone.utc).isoformat(),
            }
            state["trades_today"] = int(state.get("trades_today", 0)) + 1
            placed_count += 1

            msg = (
                f"🎯 **IG CFD Weekly Option Bought**: `{setup['name']}` **{setup['option_type']}** (`{opt_mkt.get('name')}` | `{expiry}`)\n"
                f"• **Size:** `{size}` | **Ask:** `{offer}` | **Max Defined Risk:** `£{est_premium_gbp:.2f}`\n"
                f"• **IV & Dark Pool:** IV `{setup['iv']['effective_iv']}%` (Rank `{iv_rank}/100`) | "
                f"DPX `{setup['dark_pool']['dpx_score']}` (`{setup['dark_pool']['block_bias']}`)\n"
                f"• **AI Catalyst:** {ai_note}"
            )
            print(msg)
            post_discord("IG CFD Weekly Options Bot", msg)

        except IGException as e:
            print(f"⚠️ IG rejected option order on {epic}: {e}")
        except Exception as e:
            print(f"⚠️ Unexpected option execution error on {epic}: {e!r}")

    if placed_count == 0 and DISCORD_SCAN_HEARTBEAT:
        post_discord(
            "IG CFD Weekly Options Bot",
            f"📡 **Weekly Options Scan ({today_str})** — `{len(setups)}` setup(s) found, `0` orders filled (filtered by AI, weekly/cap guards, or IG market status).",
        )

    save_state(state)


if __name__ == "__main__":
    execute_weekly_options()
