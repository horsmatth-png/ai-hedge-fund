import os
import re
import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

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
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY") or os.getenv("FINNHUB_KEY")

IG_USERNAME = os.getenv("IG_USERNAME")
IG_PASSWORD = os.getenv("IG_PASSWORD")
IG_API_KEY = os.getenv("IG_API_KEY")
IG_ACC_TYPE = os.getenv("IG_ACC_TYPE", "DEMO")
IG_CFD_ACC_NUMBER = os.getenv("IG_CFD_ACC_NUMBER") or os.getenv("IG_ACC_NUMBER")
IG_DRY_RUN = os.getenv("IG_DRY_RUN", "false").lower() in ("1", "true", "yes")

# Risk & State Config (Aligned with Oct-Nov 2026 audit: hard premium cap, no naked shorts)
STATE_FILE = "ig_options_state.json"
MAX_DAILY_OPTION_TRADES = int(os.getenv("IG_MAX_DAILY_OPTION_TRADES", "3"))
MAX_PREMIUM_PER_TRADE_GBP = float(os.getenv("IG_MAX_PREMIUM_PER_TRADE_GBP", "60.0"))
MAX_DAILY_LOSS_GBP = float(os.getenv("IG_MAX_DAILY_LOSS_GBP", "175.0"))
MAX_TICKER_LOSSES = int(os.getenv("IG_MAX_TICKER_LOSSES", "2"))
TICKER_COOLDOWN_DAYS = int(os.getenv("IG_TICKER_COOLDOWN_DAYS", "7"))

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

UA = {"User-Agent": "Mozilla/5.0 (compatible; ig-weekly-options-bot/1.0)"}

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
        return
    try:
        requests.post(
            DISCORD_WEBHOOK_URL,
            json={"username": username, "content": content},
            timeout=10,
        )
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


# ==============================================================================
# 1. FREE IMPLIED VOLATILITY & IV RANK ENGINE (yfinance Vol Indices + Option Chains)
# ==============================================================================

def compute_iv_metrics(proxy_ticker: str, iv_ticker: str) -> dict:
    """\n    Computes current Implied Volatility and 1-year IV Rank (0-100) using free\n    CBOE volatility indices (^VIX, ^VXN, ^GVZ, ^OVX) plus live ATM option chain IV\n    from the liquid ETF proxy (SPY, QQQ, GLD, USO, FXE, FXB, EWU).\n    """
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
            # Pick nearest expiry 3-10 days out for weekly IV read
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
#    Combines:
#    - Free FINRA OTC/ATS weekly non-ATS/ATS off-exchange volume feed (when reachable)
#    - Free Intraday Dark Pool Proxy (DPX): 5m block-volume bursts, Chaikin Money Flow
#      accumulation/distribution, and VWAP institutional order-flow delta on ETF proxies.
# ==============================================================================

_FINRA_CACHE = {}


def fetch_free_finra_otc_ratio(symbol: str) -> dict:
    """\n    Queries FINRA's public OTC Transparency API (free, no key required) for recent\n    off-exchange (ATS + Non-ATS) weekly share volume on liquid ETFs (SPY, QQQ, GLD, USO).\n    Falls back gracefully if FINRA endpoint is unavailable or symbol is unlisted.\n    """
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
    """\n    Free Dark Pool & Institutional Block Flow Analyzer:\n    1) Intraday 5m Block Print Proxy: detects high-volume 5m bars (>= 2.2x rolling median volume)\n       and measures net buying vs selling absorption at VWAP.\n    2) 20-day Chaikin Money Flow (CMF) for multi-day institutional accumulation/distribution.\n    3) Free FINRA OTC weekly off-exchange print check.\n    """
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
                recent = d5.tail(36)  # Last ~3 hours of regular trading
                for _, row in recent.iterrows():
                    v = float(row["Volume"])
                    if med_vol > 0 and v >= med_vol * 2.2:
                        block_count += 1
                        bar_range = max(float(row["High"] - row["Low"]), 1e-6)
                        # Close position within bar range (-1 to +1) weighted by relative block size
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


def analyze_market_setup(mkt: dict) -> dict | None:
    """\n    Evaluates whether a major index, commodity (Gold/Oil), or FX pair has:\n    1) A genuine directional breakout / catalyst move (ATR-normalized move + VWAP/EMA alignment),\n    2) Confirming Dark Pool / Off-Exchange institutional flow, and\n    3) Favorable Implied Volatility pricing for buying weekly Calls or Puts.\n    """
    spot_sym = mkt["yf_spot"]
    proxy_sym = mkt["yf_proxy"]

    try:
        dd = yf.download(spot_sym, period="3mo", interval="1d", progress=False, auto_adjust=False)
        d15 = yf.download(spot_sym, period="7d", interval="15m", progress=False, auto_adjust=False)
        if dd is None or dd.empty or d15 is None or d15.empty:
            return None
        if isinstance(dd.columns, pd.MultiIndex):
            dd.columns = dd.columns.get_level_values(0)
        if isinstance(d15.columns, pd.MultiIndex):
            d15.columns = d15.columns.get_level_values(0)

        dd = dd.dropna(subset=["High", "Low", "Close"])
        d15 = d15.dropna(subset=["High", "Low", "Close"])
        if len(dd) < 25 or len(d15) < 20:
            return None

        spot = float(d15["Close"].iloc[-1])
        prev_close = float(dd["Close"].iloc[-2])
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

        # Require a meaningful major-market move (>= 0.45 ATR) so we don't buy options in dead chop
        if abs(move_atr) < 0.45:
            return None

        if move_atr >= 0.45 and spot > ema20_15m and ema20_15m >= ema50_15m * 0.998:
            option_type = "CALL"
        elif move_atr <= -0.45 and spot < ema20_15m and ema20_15m <= ema50_15m * 1.002:
            option_type = "PUT"
        else:
            return None

        iv_meta = compute_iv_metrics(proxy_sym, mkt["yf_iv"])
        dp_meta = compute_dark_pool_flow(proxy_sym)
        headlines = fetch_macro_headlines(mkt["news_query"])

        # Require Dark Pool flow NOT to contradict option direction
        if option_type == "CALL" and dp_meta["block_bias"] == "BEARISH_DISTRIBUTION":
            return None
        if option_type == "PUT" and dp_meta["block_bias"] == "BULLISH_ACCUMULATION":
            return None

        score = min(abs(move_atr) * 28.0, 45.0)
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

        return {
            "key": mkt["key"],
            "name": mkt["name"],
            "asset_class": mkt["asset_class"],
            "ig_queries": mkt["ig_queries"],
            "strike_step": mkt["strike_step"],
            "spot": round(spot, 4 if spot < 10 else 2),
            "move_atr": round(move_atr, 2),
            "atr_14": round(atr_14, 4 if atr_14 < 1 else 2),
            "option_type": option_type,  # CALL or PUT (always BUY to open)
            "score": round(score, 1),
            "iv": iv_meta,
            "dark_pool": dp_meta,
            "headlines": headlines,
        }
    except Exception as e:
        print(f"Setup scan error ({mkt['key']}): {e!r}")
        return None


def _call_ai(prompt: str, max_tokens: int = 260) -> str:
    if GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=GROQ_API_KEY)
            models_to_try = [GROQ_MODEL, "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
            seen_models = set()
            for m in models_to_try:
                if not m or m in seen_models:
                    continue
                seen_models.add(m)
                try:
                    out = client.chat.completions.create(
                        model=m,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2,
                        max_tokens=max_tokens,
                    )
                    txt = (out.choices[0].message.content or "").strip()
                    if txt:
                        return txt
                except Exception as inner_e:
                    print(f"Groq model ({m}) warning: {inner_e!r}")
        except Exception as e:
            print(f"Groq warning: {e!r}")
    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            txt = (genai.GenerativeModel(GEMINI_MODEL).generate_content(prompt).text or "").strip()
            if txt:
                return txt
        except Exception as e:
            print(f"Gemini warning: {e!r}")
    return ""


def ai_validate_option_catalyst(setup: dict) -> tuple[bool, str]:
    """\n    Asks Groq/Gemini to verify whether the macro/news catalyst, Implied Volatility regime,\n    and Dark Pool flow justify buying a weekly CALL or PUT.\n    """
    prompt = (
        f"You are an options strategist evaluating a LONG weekly {setup['option_type']} option on {setup['name']} ({setup['asset_class']}).\n"
        f"Spot: {setup['spot']} | Move: {setup['move_atr']:+.2f}x ATR | "
        f"IV: {setup['iv']['effective_iv']}% (IV Rank {setup['iv']['iv_rank']}/100, {setup['iv']['iv_regime']}) | "
        f"Dark Pool Proxy: {setup['dark_pool']['block_bias']} (score {setup['dark_pool']['dpx_score']}, CMF20 {setup['dark_pool']['cmf_20']}, "
        f"3h block prints {setup['dark_pool']['block_prints_3h']}).\n"
        f"Headlines: {' | '.join(setup['headlines']) or 'Technical breakout without major headline'}\n\n"
        "Reply starting with 'APPROVE:' or 'SKIP:' followed by 1 concise sentence explaining the catalyst, IV edge, and dark pool alignment."
    )
    txt = _call_ai(prompt, max_tokens=160)
    if not txt:
        return True, f"APPROVE: {setup['move_atr']:+.2f}x ATR move aligned with {setup['dark_pool']['block_bias']} and IV Rank {setup['iv']['iv_rank']}."
    return txt.upper().startswith("APPROVE"), txt


# ==============================================================================
# 4. IG CFD DEMO WEEKLY OPTION EPIC RESOLVER & DEFINED-RISK EXECUTION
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


def resolve_weekly_option_epic(ig: IGService, setup: dict) -> dict | None:
    """\n    Searches IG CFD markets for a weekly CALL or PUT matching the target strike\n    (ATM when IV Rank <= 65, 1-step OTM when IV Rank > 65 to offset expensive premium).\n    """
    spot = float(setup["spot"])
    step = float(setup["strike_step"])
    opt_type = setup["option_type"]  # CALL or PUT
    iv_rank = float(setup["iv"]["iv_rank"])

    atm_strike = round(spot / step) * step
    if iv_rank > 65.0:
        target_strike = atm_strike + step if opt_type == "CALL" else atm_strike - step
    else:
        target_strike = atm_strike

    strike_str = f"{target_strike:.4f}".rstrip("0").rstrip(".") if step < 1 else str(int(round(target_strike)))

    for base_q in setup["ig_queries"]:
        for query in (f"{base_q} {strike_str} {opt_type}", f"{base_q} {opt_type}", base_q):
            try:
                res = ig.search_markets(query)
                markets = res.get("markets", []) if isinstance(res, dict) else res.to_dict("records")
                candidates = []
                for m in markets:
                    epic = str(m.get("epic", ""))
                    name = str(m.get("instrumentName", ""))
                    instr_type = str(m.get("instrumentType", ""))
                    status = str(m.get("marketStatus", ""))
                    expiry = str(m.get("expiry", ""))

                    if status != "TRADEABLE":
                        continue
                    if "OPT" not in instr_type.upper() and not epic.startswith("OP."):
                        continue
                    if opt_type not in name.upper() and f".{opt_type[0]}." not in epic.upper():
                        continue
                    # Prefer weekly expiries (exclude DFB / daily-only unless weekly is unavailable)
                    is_weekly = ("WEEK" in name.upper()) or (expiry not in ("DFB", "-") and "DAILY" not in name.upper())
                    # Extract numeric strike from instrumentName if present
                    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", name.replace(",", ""))]
                    strike_diff = min([abs(n - target_strike) for n in nums], default=999999.0)
                    candidates.append((0 if is_weekly else 1, strike_diff, m))

                if candidates:
                    candidates.sort(key=lambda x: (x[0], x[1]))
                    best = candidates[0][2]
                    return {
                        "epic": best.get("epic"),
                        "name": best.get("instrumentName"),
                        "expiry": best.get("expiry"),
                        "target_strike": target_strike,
                    }
            except Exception as e:
                print(f"IG option search warning ({query}): {e!r}")
    return None


def execute_weekly_options():
    print("==================================================")
    print("  🎯 IG CFD DEMO — WEEKLY OPTIONS (IV + DARK POOL)")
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

    setups = []
    for mkt in MARKETS:
        locked, reason = _is_market_locked(state, mkt["key"])
        if locked:
            print(f"🧊 Skipping {mkt['key']}: {reason}")
            continue
        s = analyze_market_setup(mkt)
        if s:
            setups.append(s)

    setups.sort(key=lambda x: x["score"], reverse=True)
    print(f"📊 Qualified Major Market Setups ({len(setups)}): {[(s['key'], s['option_type'], s['score']) for s in setups]}")

    if not setups:
        save_state(state)
        return

    ig = None
    if not IG_DRY_RUN:
        if not (IG_USERNAME and IG_PASSWORD and IG_API_KEY):
            print("❌ IG credentials missing.")
            return
        ig = connect_ig_cfd()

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

        # Halve max premium budget when IV Rank > 65 (expensive implied volatility)
        iv_rank = float(setup["iv"]["iv_rank"])
        budget_gbp = MAX_PREMIUM_PER_TRADE_GBP * (0.5 if iv_rank > 65.0 else 1.0)

        if IG_DRY_RUN:
            print(
                f"[DRY_RUN] BUY WEEKLY {setup['option_type']} on {setup['name']} ({setup['key']}) | "
                f"Budget £{budget_gbp:.2f} | IV Rank {iv_rank} | DPX {setup['dark_pool']['dpx_score']} | {ai_note}"
            )
            state["trades_today"] = int(state.get("trades_today", 0)) + 1
            continue

        opt_mkt = resolve_weekly_option_epic(ig, setup)
        if not opt_mkt or not opt_mkt.get("epic"):
            print(f"⚠️ No tradeable IG weekly option epic found for {setup['name']} {setup['option_type']}.")
            continue

        epic = opt_mkt["epic"]
        try:
            details = ig.fetch_market_by_epic(epic)
            snap = details.get("snapshot", {}) if isinstance(details, dict) else getattr(details, "snapshot", {})
            offer = float(snap.get("offer") or 0.0)
            if offer <= 0:
                print(f"⚠️ Invalid option ask/offer price ({offer}) on {epic}; skipping.")
                continue

            # Defined-risk sizing: max loss = size * offer (never sell/write options!)
            min_size = 0.1
            size = round(max(min_size, budget_gbp / offer), 2)
            est_premium_gbp = round(size * offer, 2)
            if est_premium_gbp > MAX_PREMIUM_PER_TRADE_GBP * 1.1:
                print(f"⛔ Option premium £{est_premium_gbp:.2f} exceeds £{MAX_PREMIUM_PER_TRADE_GBP:.2f} cap on {epic}; skipping.")
                continue

            resp = ig.create_open_position(
                currency_code="GBP",
                direction="BUY",
                epic=epic,
                expiry=opt_mkt.get("expiry") or "-",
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
            deal_ref = resp.get("dealReference") if isinstance(resp, dict) else getattr(resp, "dealReference", None)

            state["active_options"][setup["key"]] = {
                "key": setup["key"],
                "name": setup["name"],
                "epic": epic,
                "option_name": opt_mkt.get("name"),
                "option_type": setup["option_type"],
                "size": size,
                "entry_premium_pts": offer,
                "max_risk_gbp": est_premium_gbp,
                "dealReference": deal_ref,
                "opened_at": datetime.now(timezone.utc).isoformat(),
            }
            state["trades_today"] = int(state.get("trades_today", 0)) + 1

            msg = (
                f"🎯 **IG CFD Weekly Option Bought**: `{setup['name']}` **{setup['option_type']}** (`{opt_mkt.get('name')}`)\n"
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

    save_state(state)


def monitor_weekly_options():
    print("==================================================")
    print("  🔍 IG CFD WEEKLY OPTIONS — PROFIT & IV SURVEILLANCE")
    print("==================================================")
    state = load_state()
    active = state.get("active_options", {})
    if not active:
        print("📭 No active weekly option positions tracked.")
        return

    if IG_DRY_RUN or not (IG_USERNAME and IG_PASSWORD and IG_API_KEY):
        print("ℹ️ Dry-run or missing IG credentials; skipping live position poll.")
        return

    ig = connect_ig_cfd()
    pos_res = ig.fetch_open_positions()
    positions = pos_res.to_dict("records") if isinstance(pos_res, pd.DataFrame) else (pos_res.get("positions", []) if isinstance(pos_res, dict) else pos_res)

    open_by_epic = {}
    for p in positions:
        p_data = p.get("position", {}) if isinstance(p.get("position"), dict) else p
        m_data = p.get("market", {}) if isinstance(p.get("market"), dict) else p
        ep = m_data.get("epic") or p_data.get("epic")
        if ep:
            open_by_epic[ep] = (p_data, m_data)

    dirty = False
    for key, meta in list(active.items()):
        ep = meta.get("epic")
        if ep not in open_by_epic:
            # Closed or expired on broker
            max_risk = float(meta.get("max_risk_gbp") or 0.0)
            _record_loss(state, key, -max_risk)
            active.pop(key, None)
            dirty = True
            continue

        p_data, m_data = open_by_epic[ep]
        open_lvl = float(p_data.get("level") or meta.get("entry_premium_pts") or 0.0)
        bid = float(m_data.get("bid") or open_lvl)
        size = float(p_data.get("size") or meta.get("size") or 0.0)
        if open_lvl > 0:
            roi_pct = (bid - open_lvl) / open_lvl * 100.0
            pnl_gbp = (bid - open_lvl) * size
            print(f"📈 [{meta['name']} {meta['option_type']}] Entry {open_lvl} -> Bid {bid} ({roi_pct:+.1f}% | £{pnl_gbp:+.2f})")
            # Alert to take partial/full profits at +60% option gain before theta decay accelerates
            if roi_pct >= 60.0 and not meta.get("tp_alert_sent"):
                post_discord(
                    "IG CFD Weekly Options Bot",
                    f"💰 **Weekly Option Profit Target (+{roi_pct:.0f}%)**: `{meta['option_name']}` (`£{pnl_gbp:+.2f}`) — consider locking in gains before theta decay.",
                )
                meta["tp_alert_sent"] = True
                dirty = True

    if dirty:
        save_state(state)


if __name__ == "__main__":
    mode = os.getenv("RUN_MODE", "execute")
    if mode == "monitor":
        monitor_weekly_options()
    else:
        execute_weekly_options()
