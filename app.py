"""Tally (Streamlit). Paper trading only. Run with: streamlit run app.py

Upstox calls are made from this Python process, so the browser never talks to
Upstox directly and CORS does not apply. The access token is held in session
memory only: it is not written to disk, not stored with orders, and is lost
when you close the app or click Disconnect.
"""
import math
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Tally", layout="wide")

LOT, R, IV = 50, 0.06, 0.15
UND = "NSE_INDEX|Nifty 50"
BASE = "https://api.upstox.com"
IST = ZoneInfo("Asia/Kolkata")
SIM_T = 5 / 365  # simulated mode: 5 days to expiry

for key, val in {
    "orders": [], "legs": [], "sim_spot": 24000.0,
    "token": "", "live": None, "msg": "", "exps": [],
}.items():
    st.session_state.setdefault(key, val)


# ---------- pricing ----------
def N(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(s, k, T, t):
    if T <= 0:
        return max(0.0, s - k) if t == "C" else max(0.0, k - s)
    sq = IV * math.sqrt(T)
    d1 = (math.log(s / k) + (R + IV * IV / 2) * T) / sq
    d2 = d1 - sq
    if t == "C":
        return s * N(d1) - k * math.exp(-R * T) * N(d2)
    return k * math.exp(-R * T) * N(-d2) - s * N(-d1)


def market():
    """Current spot and time to expiry in years (live or simulated)."""
    L = st.session_state.live
    if L:
        return L["spot"], L["T"]
    return st.session_state.sim_spot, SIM_T


def premium(k, t):
    """Live LTP if available for this strike, otherwise the model price."""
    spot, T = market()
    L = st.session_state.live
    if L:
        row = L["chain"].loc[L["chain"]["strike"] == k]
        if not row.empty:
            v = row.iloc[0][t]
            if pd.notna(v) and v > 0:
                return float(v)
    return max(0.05, round(bs(spot, k, T, t) * 20) / 20)


# ---------- Upstox ----------
def upstox_get(path, params):
    r = requests.get(
        BASE + path, params=params, timeout=15,
        headers={"Authorization": f"Bearer {st.session_state.token}", "Accept": "application/json"},
    )
    try:
        j = r.json()
    except ValueError:
        j = {}
    if r.status_code != 200:
        errs = j.get("errors") or [{}]
        raise RuntimeError(errs[0].get("message") or f"HTTP {r.status_code}")
    return j


def load_expiries():
    today = dt.datetime.now(IST).date().isoformat()
    j = upstox_get("/v2/option/contract", {"instrument_key": UND})
    return sorted({c["expiry"] for c in j.get("data", []) if c.get("expiry") and c["expiry"] >= today})


def refresh_live():
    """Load the option chain for the selected expiry. Raises on failure."""
    exp = st.session_state.get("exp")
    if not st.session_state.token or not exp:
        return
    j = upstox_get("/v2/option/chain", {"instrument_key": UND, "expiry_date": exp})
    rows, spot = [], None
    for r in j.get("data", []):
        spot = r.get("underlying_spot_price") or spot
        ce = ((r.get("call_options") or {}).get("market_data") or {}).get("ltp")
        pe = ((r.get("put_options") or {}).get("market_data") or {}).get("ltp")
        rows.append({"strike": float(r["strike_price"]), "C": ce, "P": pe})
    if not spot or not rows:
        raise RuntimeError("chain returned no spot price or strikes")
    close = dt.datetime.combine(dt.date.fromisoformat(exp), dt.time(15, 30), tzinfo=IST)
    T = max(1e-4, (close - dt.datetime.now(IST)).total_seconds() / 86400 / 365)
    st.session_state.live = {"chain": pd.DataFrame(rows), "spot": float(spot), "T": T}


def safe_refresh():
    try:
        refresh_live()
    except Exception as e:
        st.session_state.msg = f"Feed error: {e}"


def connect():
    tok = st.session_state.get("tok", "").strip()
    st.session_state.tok = ""  # clear the box straight away
    if not tok:
        st.session_state.msg = "Paste your access token first."
        return
    st.session_state.token = tok
    try:
        exps = load_expiries()
        if not exps:
            raise RuntimeError("no upcoming expiry found")
        st.session_state.exps = exps
        st.session_state.exp = exps[0]
        refresh_live()
        st.session_state.msg = "Live data connected."
    except Exception as e:
        st.session_state.token = ""
        st.session_state.live = None
        st.session_state.msg = f"Connection failed: {e}"


def disconnect():
    st.session_state.token = ""
    st.session_state.live = None
    st.session_state.msg = "Using simulated data."


# ---------- orders and positions ----------
def positions():
    """Replay the order book into net positions, average cost and realised P&L (in lots/points)."""
    pos = {}
    for o in reversed(st.session_state.orders):
        p = pos.setdefault((o["t"], o["k"]), {"q": 0, "avg": 0.0, "r": 0.0})
        dq, f = o["s"] * o["l"], o["p"]
        if p["q"] == 0 or np.sign(p["q"]) == np.sign(dq):
            nq = p["q"] + dq
            p["avg"] = (p["avg"] * p["q"] + f * dq) / nq
            p["q"] = nq
        else:
            c = min(abs(dq), abs(p["q"]))
            p["r"] += (f - p["avg"]) * c * np.sign(p["q"])
            rem = p["q"] + dq
            if rem == 0:
                p["q"], p["avg"] = 0, 0.0
            elif np.sign(rem) == np.sign(p["q"]):
                p["q"] = rem
            else:
                p["q"], p["avg"] = rem, f
    return pos


def place(t, k, s, l=1):
    f = max(0.05, premium(k, t) + 0.5 * s)
    st.session_state.orders.insert(0, {
        "time": dt.datetime.now(IST).strftime("%H:%M:%S"), "t": t, "k": k,
        "s": s, "l": l, "p": round(f, 2)})
    st.session_state.orders = st.session_state.orders[:300]
    st.toast(f"{'Bought' if s > 0 else 'Sold'} {l} lot {k} {'CE' if t == 'C' else 'PE'} at {f:.2f} (paper)")


# ---------- strategy ----------
PRESETS = {
    "long straddle": lambda a: [("C", 1, a, 1), ("P", 1, a, 1)],
    "short strangle": lambda a: [("C", -1, a + 100, 1), ("P", -1, a - 100, 1)],
    "iron condor": lambda a: [("P", 1, a - 200, 1), ("P", -1, a - 100, 1), ("C", -1, a + 100, 1), ("C", 1, a + 200, 1)],
    "bull call": lambda a: [("C", 1, a, 1), ("C", -1, a + 100, 1)],
}


def preset(name):
    atm = round(market()[0] / 50) * 50
    st.session_state.legs = [
        {"t": t, "s": s, "k": k, "l": l, "p": premium(k, t)} for t, s, k, l in PRESETS[name](atm)]


def add_leg():
    k = float(st.session_state.fk)
    t = st.session_state.ft
    st.session_state.legs.append({
        "t": t, "s": 1 if st.session_state.fs == "Buy" else -1, "k": k,
        "l": int(st.session_state.fl), "p": premium(k, t)})


def remove_leg(i):
    st.session_state.legs.pop(i)


def send_legs():
    for g in st.session_state.legs:
        place(g["t"], g["k"], g["s"], g["l"])


def payoff_table(legs):
    spot, T = market()
    atm = round(spot / 50) * 50
    xs = np.arange(atm * 0.9, atm * 1.1 + 1, 10.0)
    exp_pl, today_pl = np.zeros_like(xs), np.zeros_like(xs)
    for g in legs:
        intr = np.maximum(0, xs - g["k"]) if g["t"] == "C" else np.maximum(0, g["k"] - xs)
        now = np.array([bs(x, g["k"], T, g["t"]) for x in xs])
        exp_pl += g["s"] * g["l"] * LOT * (intr - g["p"])
        today_pl += g["s"] * g["l"] * LOT * (now - g["p"])
    return pd.DataFrame({"At expiry": exp_pl, "Today": today_pl}, index=np.round(xs))


# ---------- backtest ----------
def backtest(f, sl, lots, n):
    rng = np.random.default_rng()
    r = 0.0004 + 0.012 * rng.standard_normal(n)
    r[0] = 0.0
    c = 24000 * np.exp(np.cumsum(r))
    fast = pd.Series(c).rolling(f).mean().values
    slow = pd.Series(c).rolling(sl).mean().values
    pos, cum, tp, trades, eq = 0, 0.0, 0.0, [], []
    for i in range(sl, n):
        pnl = pos * (c[i] - c[i - 1]) * LOT * lots
        cum += pnl
        tp += pnl
        new = 1 if fast[i] > slow[i] else -1
        if new != pos:
            cost = 2 * LOT * lots
            cum -= cost
            tp -= cost
            if pos != 0:
                trades.append(tp)
            tp, pos = 0.0, new
        eq.append(cum)
    eq = np.array(eq)
    bh = (c[sl:] - c[sl]) * LOT * lots
    dd = float(np.min(eq - np.maximum.accumulate(np.maximum(eq, 0)))) if len(eq) else 0.0
    wins = sum(1 for t in trades if t > 0)
    stats = {
        "Strategy P&L": cum, "Buy and hold P&L": float(bh[-1]), "Max drawdown": dd,
        "Trades": len(trades), "Win rate %": (wins / len(trades) * 100) if trades else 0.0,
    }
    return pd.DataFrame({"Strategy": eq, "Buy and hold": bh}), stats


# ---------- UI ----------
@st.fragment(run_every=5)
def live_board():
    if st.session_state.token:
        safe_refresh()
    else:
        st.session_state.sim_spot *= math.exp(0.0006 * np.random.standard_normal())
    spot, _ = market()
    atm = round(spot / 50) * 50
    st.caption(f"{'Live' if st.session_state.live else 'Simulated'} · spot {spot:,.2f} · ATM {atm} · paper orders only")

    head = st.columns([2, 1, 1, 2, 1, 1, 2])
    for col, name in zip(head, ["CE", "Buy", "Sell", "Strike", "Buy", "Sell", "PE"]):
        col.markdown(f"**{name}**")
    for i in range(-10, 11):
        k = atm + i * 50
        c = st.columns([2, 1, 1, 2, 1, 1, 2])
        c[0].write(f"{premium(k, 'C'):.2f}")
        c[1].button("Buy", key=f"bc{k}", on_click=place, args=("C", k, 1))
        c[2].button("Sell", key=f"sc{k}", on_click=place, args=("C", k, -1))
        c[3].markdown(f"**{k}**")
        c[4].button("Buy", key=f"bp{k}", on_click=place, args=("P", k, 1))
        c[5].button("Sell", key=f"sp{k}", on_click=place, args=("P", k, -1))
        c[6].write(f"{premium(k, 'P'):.2f}")

    st.divider()
    rows, total = [], 0.0
    for (t, k), p in positions().items():
        if not p["q"] and not p["r"]:
            continue
        ltp = premium(k, t)
        u = (ltp - p["avg"]) * p["q"] * LOT if p["q"] else 0.0
        total += u + p["r"] * LOT
        rows.append({"Contract": f"{k} {'CE' if t == 'C' else 'PE'}", "Net lots": p["q"],
                     "Avg": round(p["avg"], 2), "LTP": round(ltp, 2),
                     "Unrealised": round(u), "Realised": round(p["r"] * LOT)})
    st.metric("Total MTM", f"₹{total:,.0f}")
    st.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Contract"]), hide_index=True)


def strategy_tab():
    st.write("**Presets**")
    for col, name in zip(st.columns(4), PRESETS):
        col.button(name.title(), key=f"p_{name}", on_click=preset, args=(name,))
    legs = st.session_state.legs
    if legs:
        st.dataframe(pd.DataFrame([{
            "Side": "Buy" if g["s"] > 0 else "Sell", "Type": "CE" if g["t"] == "C" else "PE",
            "Strike": g["k"], "Lots": g["l"], "Entry": round(g["p"], 2)} for g in legs]), hide_index=True)
        for col, i in zip(st.columns(min(len(legs), 6)), range(len(legs))):
            col.button(f"Remove {i + 1}", key=f"rm{i}", on_click=remove_leg, args=(i,))
    else:
        st.info("No legs yet. Pick a preset or add one below.")

    a, b, c, d, e = st.columns(5)
    a.selectbox("Side", ["Buy", "Sell"], key="fs")
    b.selectbox("Type", ["C", "P"], key="ft")
    c.number_input("Strike", step=50, value=int(round(market()[0] / 50) * 50), key="fk")
    d.number_input("Lots", min_value=1, value=1, key="fl")
    e.write("")
    e.button("Add leg", on_click=add_leg)
    if legs:
        st.button("Send all legs to paper", on_click=send_legs, type="primary")
        df = payoff_table(legs)
        sign = np.sign(df["At expiry"].values)
        bes = [int(df.index[i]) for i in np.where(np.diff(sign) != 0)[0]]
        prem = -sum(g["s"] * g["l"] * LOT * g["p"] for g in legs)
        mx, mn = df["At expiry"].max(), df["At expiry"].min()
        m = st.columns(4)
        m[0].metric("Net premium", f"₹{abs(prem):,.0f}", "credit" if prem >= 0 else "debit")
        m[1].metric("Max profit", "Open-ended" if df["At expiry"].idxmax() in (df.index[0], df.index[-1]) else f"₹{mx:,.0f}")
        m[2].metric("Max loss", "Open-ended" if df["At expiry"].idxmin() in (df.index[0], df.index[-1]) else f"₹{mn:,.0f}")
        m[3].metric("Breakevens", " / ".join(map(str, bes)) if bes else "None in range")
        st.line_chart(df)
        st.caption("At expiry: P&L at expiry. Today: P&L at current prices and time to expiry.")


def backtest_tab():
    c = st.columns(4)
    f = c[0].number_input("Fast SMA", 2, 200, 9)
    sl = c[1].number_input("Slow SMA", 3, 400, 21)
    lots = c[2].number_input("Lots", 1, 100, 1)
    n = c[3].number_input("Bars", 60, 3000, 500)
    if st.button("Run backtest", type="primary"):
        if f >= sl:
            st.error("Fast SMA must be shorter than slow SMA.")
            return
        eq, stats = backtest(int(f), int(sl), int(lots), int(n))
        st.line_chart(eq)
        cols = st.columns(len(stats))
        for col, (k, v) in zip(cols, stats.items()):
            col.metric(k, f"{v:,.0f}" if k != "Win rate %" else f"{v:.0f}%" if k != "Trades" else str(v))
        st.caption("Simulated daily prices. Each switch costs 2 points per lot. Buy and hold uses the same bars.")


def orders_tab():
    if st.button("Reset order book"):
        st.session_state.orders = []
    if st.session_state.orders:
        df = pd.DataFrame(st.session_state.orders)
        st.dataframe(pd.DataFrame({
            "Time": df["time"], "Side": np.where(df["s"] > 0, "Buy", "Sell"),
            "Contract": df["k"].astype(str) + " " + np.where(df["t"] == "C", "CE", "PE"),
            "Lots": df["l"], "Price": df["p"]}), hide_index=True)
    else:
        st.info("No orders yet.")


with st.sidebar:
    st.header("Upstox")
    st.text_input("Access token", type="password", key="tok", help="Kept in memory for this session only.")
    st.button("Connect", on_click=connect, type="primary")
    st.button("Use simulation", on_click=disconnect)
    if st.session_state.token and st.session_state.exps:
        st.selectbox("Expiry", st.session_state.exps, key="exp", on_change=safe_refresh)
    if st.session_state.msg:
        st.caption(st.session_state.msg)

tab1, tab2, tab3, tab4 = st.tabs(["Option chain", "Strategy", "Backtest", "Orders"])
with tab1:
    live_board()
with tab2:
    strategy_tab()
with tab3:
    backtest_tab()
with tab4:
    orders_tab()
