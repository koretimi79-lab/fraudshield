"""Live dashboard: replays the test period and tracks how the service performs.

With API_URL set, every transaction goes to the FastAPI service. Without it, the
same Scorer runs inside this process, so the app also works on Streamlit Cloud.
"""

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraudshield.data import RAW_COLUMNS, REPLAY_FILE  # noqa: E402
from fraudshield.scoring import Scorer  # noqa: E402

API_URL = os.environ.get("API_URL", "").rstrip("/")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_scorer():
    return Scorer()


@st.cache_data
def load_transactions():
    return pd.read_parquet(REPLAY_FILE)


def score(rows: pd.DataFrame) -> list[dict]:
    if not API_URL:
        return load_scorer().score(rows)
    records = rows[RAW_COLUMNS].to_dict("records")
    response = requests.post(f"{API_URL}/score/batch", json=records, timeout=30)
    response.raise_for_status()
    return response.json()


def reset():
    st.session_state.update(position=0, results=[], playing=False)


def advance(count: int):
    """Score the next `count` transactions and remember the results."""
    transactions = load_transactions()
    start = st.session_state.position
    rows = transactions.iloc[start : start + count]
    for index, row, result in zip(rows.index, rows.to_dict("records"), score(rows), strict=True):
        st.session_state.results.append(
            {
                "number": index + 1,
                "amount": row["Amount"],
                "fraud": row["Class"] == 1,
                "probability": result["fraud_probability"],
                "decision": result["decision"],
                "reasons": ", ".join(
                    f"{r['feature']} (+{r['impact']:.1f})" for r in result["top_reasons"]
                ),
            }
        )
    st.session_state.position = start + len(rows)
    if st.session_state.position >= len(transactions):
        st.session_state.playing = False


def running_totals(results: list[dict], fee: float) -> pd.DataFrame:
    df = pd.DataFrame(results)
    flagged = df["decision"] != "approve"
    caught = (flagged & df["fraud"]).cumsum()
    df["alerts"] = flagged.cumsum()
    df["caught"] = caught
    df["frauds"] = df["fraud"].cumsum()
    df["precision"] = caught / df["alerts"].where(df["alerts"] > 0)
    df["recall"] = caught / df["frauds"].where(df["frauds"] > 0)
    fees = (flagged & ~df["fraud"]).cumsum() * fee
    df["saved"] = (df["amount"] * (flagged & df["fraud"])).cumsum() - fees
    return df


def chart(df, lines, tickformat, y_range=None):
    # Keep the chart light during long replays by drawing at most about 1,000 points.
    step = max(1, len(df) // 1000)
    shown = pd.concat([df.iloc[::step], df.tail(1)]).drop_duplicates("number")
    figure = go.Figure()
    for column, name, color in lines:
        figure.add_scatter(
            x=shown["number"], y=shown[column], name=name, line={"color": color, "width": 2}
        )
    figure.update_layout(
        height=300,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        hovermode="x unified",
        showlegend=len(lines) > 1,
        legend={"orientation": "h", "y": 1.15},
        font={"color": MUTED},
        hoverlabel={"font": {"color": INK}},
        xaxis={"title": "Transactions processed", "gridcolor": GRID},
        yaxis={"tickformat": tickformat, "gridcolor": GRID, "range": y_range},
    )
    return figure


def percent(value) -> str:
    return "–" if pd.isna(value) else f"{value:.0%}"


def show_results(fee: float):
    if not st.session_state.results:
        st.info("Press Start to replay the test period.")
        return

    df = running_totals(st.session_state.results, fee)
    last = df.iloc[-1]
    tiles = st.columns(5)
    tiles[0].metric("Transactions", f"{len(df):,}")
    tiles[1].metric("Alerts", f"{last['alerts']:,}")
    tiles[2].metric("Precision", percent(last["precision"]))
    tiles[3].metric("Recall", percent(last["recall"]))
    tiles[4].metric("Money saved", f"${last['saved']:,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Precision and recall so far")
        lines = [("precision", "Precision", BLUE), ("recall", "Recall", ORANGE)]
        st.plotly_chart(chart(df, lines, ".0%", [0, 1.05]), key="quality")
    with right:
        st.subheader("Money saved so far")
        st.plotly_chart(chart(df, [("saved", "Saved", BLUE)], "$,.0f"), key="saved")

    st.subheader("Latest alerts")
    alerts = df[df["decision"] != "approve"].tail(50).iloc[::-1]
    alerts = alerts.assign(outcome=alerts["fraud"].map({True: "✅ Fraud", False: "⚠️ False alarm"}))
    st.dataframe(
        alerts[["number", "amount", "probability", "decision", "outcome", "reasons"]],
        hide_index=True,
        width="stretch",
        column_config={
            "number": "Transaction",
            "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "probability": st.column_config.NumberColumn("Model score", format="%.3f"),
            "decision": "Decision",
            "outcome": "What it was",
            "reasons": st.column_config.TextColumn("Top reasons", width="large"),
        },
    )


if "results" not in st.session_state:
    reset()

scorer = load_scorer()
st.title("🛡️ FraudShield")
st.caption(
    f"Replaying {len(load_transactions()):,} real card transactions the model never trained on. "
    f"Scored by {'the API at ' + API_URL if API_URL else 'the model inside this app'}. "
    f"Review from {scorer.review:.2f}, block from {scorer.block:.2f}."
)

controls = st.columns([1, 1, 3])
if controls[0].button(
    "Pause" if st.session_state.playing else "Start", type="primary", width="stretch"
):
    st.session_state.playing = not st.session_state.playing
    st.rerun()
if controls[1].button("Reset", width="stretch"):
    reset()
    st.rerun()
speed = controls[2].select_slider("Transactions per second", [1, 10, 50, 100, 250, 500], value=250)


@st.fragment(run_every=1.0 if st.session_state.playing else None)
def live():
    if st.session_state.playing:
        try:
            advance(speed)
        except requests.RequestException as error:
            st.session_state.playing = False
            st.error(f"The API did not answer, so the replay is paused. {error}")
            return
        if not st.session_state.playing:
            st.rerun()  # reached the end: redraw the button and stop the timer
    show_results(scorer.fee)


live()

st.caption(
    "Money saved is the fraud caught minus a $5 review for each false alarm. "
    "Fraud labels appear instantly here; a real bank waits days or weeks for them."
)
