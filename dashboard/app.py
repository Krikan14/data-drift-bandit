from pathlib import Path
import sys
from typing import Iterable

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_CONFIG


st.set_page_config(
    page_title="ML Drift Monitoring Dashboard",
    layout="wide",
)


ACTION_LABELS = ["Alert", "Delay intervention", "Trigger retraining"]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _status_label(latest_drift_score: float, threshold: float) -> str:
    if latest_drift_score > threshold:
        return "Drift Detected"
    if latest_drift_score > threshold * 0.75:
        return "Drift Warning"
    return "Stable"


def _status_color(status: str) -> str:
    if status == "Drift Detected":
        return "#b42318"
    if status == "Drift Warning":
        return "#b54708"
    return "#027a48"


def _reward_color(reward: float) -> str:
    if reward > 0:
        return "#027a48"
    if reward < 0:
        return "#b42318"
    return "#475467"


def _format_signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}"


def _best_action(row: pd.Series) -> str:
    values = row[["value_alert", "value_delay", "value_retrain"]].astype(float).values
    return ACTION_LABELS[int(values.argmax())]


def _filter_by_actions(df: pd.DataFrame, actions: Iterable[str]) -> pd.DataFrame:
    selected_actions = list(actions)
    if not selected_actions:
        return df.iloc[0:0]
    return df[df["action_name"].isin(selected_actions)]


def _score_line(value: float, threshold: float) -> str:
    if threshold <= 0:
        return "Threshold is not configured."
    ratio = value / threshold
    if ratio >= 1:
        return f"{ratio:.1f}x above threshold"
    return f"{ratio:.1f}x of threshold"


def _plot_frame(df: pd.DataFrame, index_column: str, columns: list[str]) -> pd.DataFrame:
    available = [column for column in columns if column in df.columns]
    if not available:
        return pd.DataFrame()
    return df.set_index(index_column)[available]


config = DEFAULT_CONFIG
episode_df = _read_csv(config.episode_log_path)
action_df = _read_csv(config.action_log_path)
clean_predictions = _read_csv(config.clean_prediction_log_path)
drift_predictions = _read_csv(config.latest_drift_prediction_log_path)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        .section-panel {
            border: 1px solid #d0d5dd;
            border-radius: 8px;
            padding: 1rem;
            background: #ffffff;
        }
        .status-panel {
            border-radius: 8px;
            color: white;
            padding: 1rem 1.1rem;
        }
        .reward-panel {
            border: 1px solid #d0d5dd;
            border-left: 8px solid var(--reward-color);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            background: #ffffff;
        }
        .muted {
            color: #667085;
            font-size: 0.92rem;
        }
        .large-number {
            font-size: 2.1rem;
            font-weight: 700;
            line-height: 1.1;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Detection and Mitigation of ML Performance Degradation")
st.caption("CNN deployment monitoring with repeated drift simulation and epsilon-greedy bandit mitigation.")

if episode_df.empty:
    st.warning(
        "No experiment artifacts found yet. Run `python main.py` first, then refresh this dashboard."
    )
    st.stop()

episode_df = episode_df.copy()
episode_df["episode"] = episode_df["episode"].astype(int)
episode_df["reward"] = episode_df["reward"].astype(float)
episode_df["drift_score"] = episode_df["drift_score"].astype(float)
episode_df["drift_detected"] = episode_df["drift_detected"].astype(bool)

latest = episode_df.iloc[-1]
latest_score = float(latest["drift_score"])
status = _status_label(latest_score, config.drift_threshold)
status_color = _status_color(status)
best_action = _best_action(latest)

with st.sidebar:
    st.header("Dashboard Controls")
    episode_range = st.slider(
        "Episode range",
        min_value=int(episode_df["episode"].min()),
        max_value=int(episode_df["episode"].max()),
        value=(int(episode_df["episode"].min()), int(episode_df["episode"].max())),
    )
    action_options = list(episode_df["action_name"].dropna().unique())
    selected_actions = st.multiselect(
        "Actions",
        options=action_options,
        default=action_options,
    )
    drift_only = st.checkbox("Show drift-confirmed episodes only", value=False)
    selected_episode = st.selectbox(
        "Inspect episode",
        options=episode_df["episode"].tolist(),
        index=len(episode_df) - 1,
    )
    st.divider()
    st.metric("Configured Threshold", f"{config.drift_threshold:.4f}")
    st.metric("Exploration Rate", f"{config.epsilon:.2f}")

filtered_df = episode_df[
    episode_df["episode"].between(episode_range[0], episode_range[1])
].copy()
filtered_df = _filter_by_actions(filtered_df, selected_actions)
if drift_only:
    filtered_df = filtered_df[filtered_df["drift_detected"]]

selected_row = episode_df[episode_df["episode"] == selected_episode].iloc[0]
total_reward = float(filtered_df["reward"].sum()) if not filtered_df.empty else 0.0
mean_reward = float(filtered_df["reward"].mean()) if not filtered_df.empty else 0.0
positive_rewards = int((filtered_df["reward"] > 0).sum()) if not filtered_df.empty else 0
reward_rate = positive_rewards / len(filtered_df) if len(filtered_df) else 0.0

top_cols = st.columns([1.4, 1.1])
with top_cols[0]:
    st.markdown(
        f"""
        <div class="status-panel" style="background: {status_color};">
            <h3 style="margin: 0;">System Status: {status}</h3>
            <p style="margin: 0.35rem 0 0 0;">
                Latest drift score: <b>{latest_score:.4f}</b> |
                Threshold: <b>{config.drift_threshold:.4f}</b> |
                {_score_line(latest_score, config.drift_threshold)}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with top_cols[1]:
    latest_reward = float(latest["reward"])
    st.markdown(
        f"""
        <div class="reward-panel" style="--reward-color: {_reward_color(latest_reward)};">
            <div class="muted">Latest Bandit Reward</div>
            <div class="large-number" style="color: {_reward_color(latest_reward)};">
                {_format_signed(latest_reward)}
            </div>
            <div>Action: <b>{latest["action_name"]}</b> | Best learned action: <b>{best_action}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

metric_cols = st.columns(5)
metric_cols[0].metric("Episodes Shown", len(filtered_df))
metric_cols[1].metric("Cumulative Reward", _format_signed(total_reward, 1))
metric_cols[2].metric("Mean Reward", _format_signed(mean_reward, 2))
metric_cols[3].metric("Positive Reward Episodes", f"{positive_rewards} ({reward_rate:.0%})")
metric_cols[4].metric("Drift Confirmed", int(filtered_df["drift_detected"].sum()) if not filtered_df.empty else 0)

if filtered_df.empty:
    st.info("No episodes match the current filters. Adjust the sidebar controls to restore the view.")
    st.stop()

overview_tab, reward_tab, drift_tab, prediction_tab, evidence_tab = st.tabs(
    [
        "Overview",
        "Reward Learning",
        "Drift Explorer",
        "Predictions",
        "Report Evidence",
    ]
)

with overview_tab:
    st.subheader("Run Summary")
    summary_cols = st.columns(4)
    summary_cols[0].metric(
        "Confidence Before Drift",
        f"{float(latest['confidence_before_drift']):.4f}",
    )
    summary_cols[1].metric(
        "Confidence After Drift",
        f"{float(latest['confidence_after_drift']):.4f}",
        delta=f"{float(latest['confidence_after_drift']) - float(latest['confidence_before_drift']):+.4f}",
    )
    summary_cols[2].metric(
        "Entropy Before Drift",
        f"{float(latest['entropy_before_drift']):.4f}",
    )
    summary_cols[3].metric(
        "Entropy After Drift",
        f"{float(latest['entropy_after_drift']):.4f}",
        delta=f"{float(latest['entropy_after_drift']) - float(latest['entropy_before_drift']):+.4f}",
    )

    chart_cols = st.columns(2)
    with chart_cols[0]:
        st.markdown("**Drift Score and Threshold**")
        drift_chart = _plot_frame(filtered_df, "episode", ["drift_score"])
        drift_chart["threshold"] = config.drift_threshold
        st.line_chart(drift_chart)

    with chart_cols[1]:
        st.markdown("**Confidence and Entropy Shift**")
        st.line_chart(
            _plot_frame(
                filtered_df,
                "episode",
                [
                    "confidence_before_drift",
                    "confidence_after_drift",
                    "entropy_before_drift",
                    "entropy_after_drift",
                ],
            )
        )

    st.markdown("**Episode Timeline**")
    timeline_columns = [
        "episode",
        "drift_detected",
        "action_name",
        "reward",
        "drift_score",
        "anomaly_ratio",
        "action_message",
    ]
    st.dataframe(
        filtered_df[timeline_columns],
        width="stretch",
        hide_index=True,
    )

with reward_tab:
    st.subheader("Bandit Reward Signal")
    reward_cols = st.columns([1, 1])
    with reward_cols[0]:
        st.markdown("**Reward Over Episodes**")
        st.line_chart(_plot_frame(filtered_df, "episode", ["reward"]))
    with reward_cols[1]:
        st.markdown("**Action-Value Estimates**")
        st.line_chart(
            _plot_frame(filtered_df, "episode", ["value_alert", "value_delay", "value_retrain"])
        )

    st.markdown("**Reward Scorecard**")
    scorecard = filtered_df[
        [
            "episode",
            "action_name",
            "reward",
            "drift_score",
            "drift_severity",
            "value_alert",
            "value_delay",
            "value_retrain",
        ]
    ].copy()
    st.dataframe(scorecard, width="stretch", hide_index=True)

    st.markdown("**Selected Action Mix**")
    action_counts = (
        filtered_df["action_name"]
        .value_counts()
        .rename_axis("action")
        .reset_index(name="episodes")
    )
    st.bar_chart(action_counts.set_index("action"))

with drift_tab:
    st.subheader(f"Episode {int(selected_row['episode'])} Details")
    detail_cols = st.columns(4)
    detail_cols[0].metric("Action", str(selected_row["action_name"]))
    detail_cols[1].metric("Reward", _format_signed(float(selected_row["reward"]), 1))
    detail_cols[2].metric("Drift Score", f"{float(selected_row['drift_score']):.4f}")
    detail_cols[3].metric("Anomaly Ratio", f"{float(selected_row['anomaly_ratio']):.4f}")

    st.progress(
        min(float(selected_row["drift_score"]) / max(config.drift_threshold, 1e-12), 1.0),
        text=f"Drift score progress toward threshold: {_score_line(float(selected_row['drift_score']), config.drift_threshold)}",
    )

    drift_cols = st.columns(2)
    with drift_cols[0]:
        st.markdown("**Scenario Settings**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "brightness_factor": selected_row["brightness_factor"],
                        "noise_std": selected_row["noise_std"],
                        "blur_kernel_size": selected_row["blur_kernel_size"],
                    }
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    with drift_cols[1]:
        st.markdown("**Action Outcome**")
        st.info(str(selected_row["action_message"]))

    st.markdown("**Drift Components Across Filtered Episodes**")
    st.line_chart(
        _plot_frame(
            filtered_df,
            "episode",
            ["confidence_drop", "entropy_increase", "anomaly_ratio", "drift_score"],
        )
    )

with prediction_tab:
    st.subheader("Prediction Confidence Logs")
    sample_count = st.slider("Rows to preview", min_value=10, max_value=100, value=25, step=5)

    prediction_cols = st.columns(2)
    with prediction_cols[0]:
        st.markdown("**Clean Deployment Predictions**")
        if clean_predictions.empty:
            st.info("Clean prediction log not found.")
        else:
            st.line_chart(clean_predictions.set_index("image_index")[["confidence_score"]])
            st.dataframe(clean_predictions.head(sample_count), width="stretch", hide_index=True)

    with prediction_cols[1]:
        st.markdown("**Latest Drifted Deployment Predictions**")
        if drift_predictions.empty:
            st.info("Latest drift prediction log not found.")
        else:
            st.line_chart(drift_predictions.set_index("image_index")[["confidence_score"]])
            st.dataframe(drift_predictions.head(sample_count), width="stretch", hide_index=True)

    if not clean_predictions.empty and not drift_predictions.empty:
        st.markdown("**Clean vs Latest Drift Confidence**")
        comparison = pd.DataFrame(
            {
                "image_index": clean_predictions["image_index"],
                "clean_confidence": clean_predictions["confidence_score"],
                "latest_drift_confidence": drift_predictions["confidence_score"],
            }
        ).set_index("image_index")
        st.line_chart(comparison)

with evidence_tab:
    st.subheader("Report Evidence")
    st.markdown(
        "Use this section for final-report screenshots: it keeps the reward signal, drift score, and saved figures in one place."
    )

    evidence_cols = st.columns(3)
    evidence_cols[0].metric("Latest Reward", _format_signed(float(latest["reward"]), 1))
    evidence_cols[1].metric("Cumulative Reward", _format_signed(float(episode_df["reward"].sum()), 1))
    evidence_cols[2].metric("Best Learned Action", best_action)

    plot_cols = st.columns(2)
    model_plot = config.plots_dir / "model_monitoring.png"
    bandit_plot = config.plots_dir / "bandit_learning.png"
    with plot_cols[0]:
        if model_plot.exists():
            st.image(str(model_plot), caption="Model monitoring overview")
        else:
            st.info("Model monitoring plot not found.")

    with plot_cols[1]:
        if bandit_plot.exists():
            st.image(str(bandit_plot), caption="Bandit learning overview")
        else:
            st.info("Bandit learning plot not found.")

    with st.expander("Episode results table", expanded=True):
        st.dataframe(episode_df, width="stretch", hide_index=True)

    with st.expander("Bandit action log"):
        if action_df.empty:
            st.info("Bandit action log not found.")
        else:
            st.dataframe(action_df, width="stretch", hide_index=True)
