import math

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

st.set_page_config(page_title="Investing Dashboard", layout="wide")

UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "ITC", "SBIN", "LT",
    "HINDUNILVR", "AXISBANK", "KOTAKBANK", "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO",
    "BAJFINANCE", "NTPC", "POWERGRID", "ONGC", "TATAMOTORS", "TATASTEEL", "JSWSTEEL",
    "ADANIPORTS", "COALINDIA", "M&M", "HCLTECH", "WIPRO", "TECHM", "ASIANPAINT", "NESTLEIND",
    "BAJAJFINSV", "DRREDDY", "CIPLA", "DIVISLAB", "EICHERMOT", "HEROMOTOCO", "GRASIM",
    "HINDALCO", "BPCL", "INDUSINDBK", "APOLLOHOSP", "TRENT", "BEL", "HAL", "PFC", "RECLTD",
    "IRFC", "PNB", "BANKBARODA", "CANBK", "TATAPOWER", "DLF", "VEDL", "SIEMENS", "ABB",
    "PIDILITIND", "GAIL", "IOC", "ZOMATO", "JIOFIN", "LTIM", "CHOLAFIN", "MUTHOOTFIN",
]


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def add_indicators(df):
    df = df.copy()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["RSI"] = rsi(df["Close"])
    df["ATR"] = atr(df)
    df["VolAvg"] = df["Volume"].rolling(20).mean()
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(symbol, period="1y"):
    df = yf.download(f"{symbol}.NS", period=period, auto_adjust=True, progress=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return add_indicators(df.dropna())


def build_setup(df, capital, risk_pct, rr):
    last = df.iloc[-1]
    entry = float(last["Close"])
    swing_low = float(df["Low"].tail(10).min())
    stop = min(swing_low, entry - 1.5 * float(last["ATR"]))
    risk = entry - stop
    if risk <= 0:
        return None
    qty = math.floor((capital * risk_pct / 100) / risk)
    qty = min(qty, math.floor(capital / entry))
    if qty < 1:
        return None
    return {
        "Entry": round(entry, 2),
        "Stop": round(stop, 2),
        "Target": round(entry + rr * risk, 2),
        "Qty": qty,
        "Invest": round(qty * entry, 2),
        "Max loss": round(qty * risk, 2),
        "Max gain": round(qty * rr * risk, 2),
        "RSI": round(float(last["RSI"]), 1),
        "Vol x": round(float(last["Volume"] / last["VolAvg"]), 2),
    }


def pullback_ok(df):
    l = df.iloc[-1]
    uptrend = l["Close"] > l["SMA50"] > l["SMA200"]
    near_ema = abs(l["Close"] - l["EMA20"]) / l["EMA20"] <= 0.03
    return bool(uptrend and near_ema and 40 <= l["RSI"] <= 55)


def breakout_ok(df):
    l = df.iloc[-1]
    high20 = df["High"].iloc[-21:-1].max()
    uptrend = l["Close"] > l["SMA50"] > l["SMA200"]
    return bool(uptrend and l["Close"] > high20 and l["Volume"] > 1.3 * l["VolAvg"] and l["RSI"] < 75)


def chart(df, symbol, setup=None):
    d = df.tail(150)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name=symbol), 1, 1)
    for col, color in [("EMA20", "orange"), ("SMA50", "blue"), ("SMA200", "purple")]:
        fig.add_trace(go.Scatter(x=d.index, y=d[col], name=col, line=dict(color=color, width=1)), 1, 1)
    if setup:
        fig.add_hline(y=setup["Entry"], line_dash="dot", annotation_text="Entry", row=1, col=1)
        fig.add_hline(y=setup["Stop"], line_color="red", annotation_text="Stop", row=1, col=1)
        fig.add_hline(y=setup["Target"], line_color="green", annotation_text="Target", row=1, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["Volume"], name="Volume"), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["RSI"], name="RSI"), 3, 1)
    fig.add_hline(y=70, line_dash="dash", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", row=3, col=1)
    fig.update_layout(height=800, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10))
    return fig


# ---------------- Mutual funds ----------------
@st.cache_data(ttl=3600, show_spinner=False)
def mf_search(q):
    r = requests.get("https://api.mfapi.in/mf/search", params={"q": q}, timeout=20)
    return r.json()


@st.cache_data(ttl=3600, show_spinner=False)
def mf_nav(code):
    r = requests.get(f"https://api.mfapi.in/mf/{code}", timeout=30).json()
    df = pd.DataFrame(r["data"])
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df["nav"] = df["nav"].astype(float)
    return r["meta"], df.sort_values("date").set_index("date")


tab_swing, tab_mf = st.tabs(["Swing screener", "Mutual fund dip tracker"])

with tab_swing:
    st.caption("Rule-based shortlist for learning and planning. Not investment advice. Place orders yourself.")
    c1, c2, c3, c4 = st.columns(4)
    capital = c1.number_input("Swing capital (INR)", 5000, 1000000, 50000, 5000)
    risk_pct = c2.slider("Risk per trade (% of capital)", 0.5, 3.0, 1.5, 0.5)
    rr = c3.slider("Reward : risk", 1.5, 4.0, 2.0, 0.5)
    style = c4.selectbox("Setup", ["Pullback", "Breakout", "Both"])

    if st.button("Run screener", type="primary"):
        rows, bar = [], st.progress(0.0)
        for i, sym in enumerate(UNIVERSE):
            bar.progress((i + 1) / len(UNIVERSE))
            try:
                df = load_prices(sym)
                if df is None or len(df) < 210:
                    continue
                hits = []
                if style in ("Pullback", "Both") and pullback_ok(df):
                    hits.append("Pullback")
                if style in ("Breakout", "Both") and breakout_ok(df):
                    hits.append("Breakout")
                if not hits:
                    continue
                s = build_setup(df, capital, risk_pct, rr)
                if s:
                    rows.append({"Symbol": sym, "Setup": "+".join(hits), **s})
            except Exception:
                continue
        bar.empty()
        st.session_state["results"] = pd.DataFrame(rows)

    res = st.session_state.get("results")
    if res is not None:
        if res.empty:
            st.info("No stocks match today. Waiting is a valid trade.")
        else:
            st.dataframe(res, use_container_width=True, hide_index=True)
            pick = st.selectbox("Chart", res["Symbol"])
            df = load_prices(pick)
            setup = res[res["Symbol"] == pick].iloc[0].to_dict()
            st.plotly_chart(chart(df, pick, setup), use_container_width=True)
            st.write(
                f"Buy {setup['Qty']} shares near {setup['Entry']}. Stop {setup['Stop']}, target {setup['Target']}. "
                f"Risk {setup['Max loss']}, reward {setup['Max gain']}. Exit at the stop even if you hope for a rebound."
            )

    st.divider()
    st.subheader("Check any stock")
    sym = st.text_input("NSE symbol", "RELIANCE").upper().strip()
    if sym:
        df = load_prices(sym)
        if df is None:
            st.warning("No data found.")
        else:
            s = build_setup(df, capital, risk_pct, rr)
            st.plotly_chart(chart(df, sym, s), use_container_width=True)
            if s:
                st.json(s)

with tab_mf:
    st.write("Drop from the 1-year high NAV, with deployment levels.")
    default_funds = ["Parag Parikh Flexi Cap Fund Direct Growth", "Bandhan Small Cap Fund Direct Growth"]
    levels = {
        0: [5, 10, 15],
        1: [10, 20, 30],
    }
    reserve = st.number_input("Dip reserve (INR)", 0, 5000000, 100000, 10000)
    for i, name in enumerate(default_funds):
        try:
            results = mf_search(name)
        except requests.RequestException as e:
            st.error(f"Could not reach mfapi.in: {type(e).__name__}. On a corporate network this is usually the proxy.")
            break
        if not results:
            st.warning(f"No match for {name}")
            continue
        opts = {f"{r['schemeName']} ({r['schemeCode']})": r["schemeCode"] for r in results}
        choice = st.selectbox(name, list(opts), key=f"mf{i}")
        meta, nav = mf_nav(opts[choice])
        last = nav["nav"].iloc[-1]
        high = nav.loc[nav.index >= nav.index[-1] - pd.Timedelta(days=365), "nav"].max()
        dd = (last / high - 1) * 100
        st.metric(meta["scheme_name"], f"{last:.2f}", f"{dd:.1f}% from 1Y high")
        shares = [20, 30, 50]
        st.table(pd.DataFrame({
            "Drop level": [f"-{x}%" for x in levels[i]],
            "Trigger NAV": [round(high * (1 - x / 100), 2) for x in levels[i]],
            "Invest % of reserve": shares,
            "Amount": [reserve * s / 100 / 2 for s in shares],
            "Hit": [dd <= -x for x in levels[i]],
        }))
        st.line_chart(nav["nav"].tail(365))
    st.caption("Amounts assume the reserve is split evenly between the two funds.")
