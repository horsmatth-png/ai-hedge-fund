import os
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from dotenv import load_dotenv
from trading_ig import IGService

load_dotenv()

DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")
IG_USERNAME = os.getenv("IG_USERNAME")
IG_PASSWORD = os.getenv("IG_PASSWORD")
IG_API_KEY = os.getenv("IG_API_KEY")
IG_ACC_TYPE = os.getenv("IG_ACC_TYPE", "DEMO")
IG_CFD_ACC_NUMBER = os.getenv("IG_CFD_ACC_NUMBER") or os.getenv("IG_ACC_NUMBER")
IG_DRY_RUN = os.getenv("IG_DRY_RUN", "false").lower() in ("1", "true", "yes")

STATE_FILE = "ig_options_state.json"
MAX_TICKER_LOSSES = int(os.getenv("IG_MAX_TICKER_LOSSES", "2"))
TICKER_COOLDOWN_DAYS = int(os.getenv("IG_TICKER_COOLDOWN_DAYS", "7"))
TP_ALERT_ROI_PCT = float(os.getenv("IG_OPTION_TP_ALERT_PCT", "60.0"))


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


def _record_loss(state: dict, key: str, pl_gbp: float):
    if pl_gbp < 0:
        hist = state.setdefault("ticker_loss_history", {})
        rec = hist.get(key, {"losses": 0, "locked_until": None})
        rec["losses"] = int(rec.get("losses", 0)) + 1
        if rec["losses"] >= MAX_TICKER_LOSSES:
            rec["locked_until"] = (
                datetime.now(timezone.utc) + timedelta(days=TICKER_COOLDOWN_DAYS)
            ).isoformat()
        hist[key] = rec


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


def monitor_open_options():
    print("==================================================")
    print("  🔍 IG CFD WEEKLY OPTIONS — DEDICATED MONITOR")
    print("==================================================")
    state = load_state()
    active = state.get("active_options", {})
    if not active:
        print("📭 No active weekly option positions tracked in state.")
        return

    if IG_DRY_RUN:
        print("ℹ️ IG_DRY_RUN=true; skipping live IG open-position poll.")
        return

    if not (IG_USERNAME and IG_PASSWORD and IG_API_KEY):
        print("❌ IG credentials missing.")
        return

    ig = connect_ig_cfd()
    pos_res = ig.fetch_open_positions()
    if isinstance(pos_res, pd.DataFrame):
        positions = pos_res.to_dict("records")
    elif isinstance(pos_res, dict):
        positions = pos_res.get("positions", [])
    else:
        positions = list(pos_res or [])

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
            max_risk = float(meta.get("max_risk_gbp") or 0.0)
            _record_loss(state, key, -max_risk)
            active.pop(key, None)
            dirty = True
            print(f"🧹 [{key}] Option {ep} no longer open on IG; removed from active tracking.")
            continue

        p_data, m_data = open_by_epic[ep]
        open_lvl = float(p_data.get("level") or meta.get("entry_premium_pts") or 0.0)
        bid = float(m_data.get("bid") or open_lvl)
        size = float(p_data.get("size") or meta.get("size") or 0.0)

        if open_lvl > 0:
            roi_pct = (bid - open_lvl) / open_lvl * 100.0
            pnl_gbp = (bid - open_lvl) * size
            print(
                f"📈 [{meta.get('name', key)} {meta.get('option_type', '')}] "
                f"Entry {open_lvl} -> Bid {bid} ({roi_pct:+.1f}% | £{pnl_gbp:+.2f})"
            )
            if roi_pct >= TP_ALERT_ROI_PCT and not meta.get("tp_alert_sent"):
                msg = (
                    f"💰 **Weekly Option Profit Target (+{roi_pct:.0f}%)**: "
                    f"`{meta.get('option_name', ep)}` (`£{pnl_gbp:+.2f}`) — "
                    f"consider locking in gains before theta decay accelerates."
                )
                print(msg)
                post_discord("IG CFD Options Monitor", msg)
                meta["tp_alert_sent"] = True
                dirty = True

    if dirty:
        save_state(state)


if __name__ == "__main__":
    monitor_open_options()
