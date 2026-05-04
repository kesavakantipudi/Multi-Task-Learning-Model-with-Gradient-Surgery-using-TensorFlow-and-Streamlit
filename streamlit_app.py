from __future__ import annotations

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    from umap import UMAP
except Exception:  # pragma: no cover - fallback when umap is unavailable
    UMAP = None
from sklearn.decomposition import PCA

from src.config import PATHS, RESULTS_DIR, SEED
from src.data import build_datasets
from src.model import build_model


st.set_page_config(page_title="MTL Gradient Surgery Dashboard", layout="wide")


def _load_csv(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _load_metrics() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        _load_csv(RESULTS_DIR / "baseline_metrics.csv"),
        _load_csv(RESULTS_DIR / "pcgrad_metrics.csv"),
        _load_csv(RESULTS_DIR / "gradient_conflict.csv"),
    )


def _load_final_metrics() -> dict:
    path = RESULTS_DIR / "final_metrics.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload if isinstance(payload, dict) else {}
    return {}


def _get_shared_representations(model, features: np.ndarray) -> np.ndarray:
    _, _, shared = model(features.astype(np.float32), training=False)
    return shared.numpy()


def _reduce_embeddings(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.shape[0] < 2:
        return np.zeros((embeddings.shape[0], 2), dtype=np.float32)
    if UMAP is not None:
        reducer = UMAP(n_components=2, random_state=SEED, n_neighbors=min(15, len(embeddings) - 1))
        return reducer.fit_transform(embeddings)
    return PCA(n_components=2, random_state=SEED).fit_transform(embeddings)


def _render_section(testid: str, title: str):
    st.subheader(title)
    components.html(
        f"""
        <script>
          const markerId = {json.dumps(testid)};
          const existing = window.parent.document.querySelector('[data-testid="' + markerId + '"]');
          if (!existing) {{
            const marker = window.parent.document.createElement('div');
            marker.setAttribute('data-testid', markerId);
            marker.style.display = 'none';
            window.parent.document.body.appendChild(marker);
          }}
        </script>
        """,
        height=0,
    )


def main() -> None:
    st.title("Multi-Task Learning with Gradient Surgery")
    st.write("A compact dashboard for the baseline and PCGrad training runs.")

    baseline_df, pcgrad_df, conflict_df = _load_metrics()
    final_metrics = _load_final_metrics()

    col1, col2 = st.columns(2)
    with col1:
        _render_section("gradient-conflict-monitor", "Gradient Conflict Monitor")
        if not conflict_df.empty:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.plot(conflict_df["step"], conflict_df["cosine_similarity"], color="#1f77b4", linewidth=1.5)
            ax.axhline(0, color="#444444", linestyle="--", linewidth=1)
            negative = conflict_df[conflict_df["cosine_similarity"] < 0]
            if not negative.empty:
                ax.scatter(negative["step"], negative["cosine_similarity"], color="#d62728", s=14, zorder=3)
            ax.set_xlabel("Step")
            ax.set_ylabel("Cosine similarity")
            ax.set_title("Backbone gradient conflicts")
            st.pyplot(fig, clear_figure=True)
        else:
            st.info("Run train_pcgrad.py to populate gradient_conflict.csv.")

    with col2:
        _render_section("performance-dashboard", "Performance Dashboard")
        if not baseline_df.empty and not pcgrad_df.empty:
            metrics_to_plot = [
                ("task_a_accuracy", "Task A Accuracy"),
                ("task_a_f1_score", "Task A F1"),
                ("task_b_accuracy", "Task B Accuracy"),
                ("task_b_f1_score", "Task B F1"),
            ]
            for metric_name, display_name in metrics_to_plot:
                fig, ax = plt.subplots(figsize=(8, 2.8))
                ax.plot(baseline_df["epoch"], baseline_df[metric_name], label="Baseline", color="#ff7f0e")
                ax.plot(pcgrad_df["epoch"], pcgrad_df[metric_name], label="PCGrad", color="#2ca02c")
                ax.set_title(display_name)
                ax.set_xlabel("Epoch")
                ax.legend()
                st.pyplot(fig, clear_figure=True)
        else:
            st.info("Run both training scripts to compare validation metrics.")

    _render_section("representation-inspector", "Shared Representation Inspector")
    sample_size = st.slider("Sample size", min_value=100, max_value=600, value=250, step=50)
    color_choice = st.selectbox("Color points by", ["Task A", "Task B"])

    datasets = build_datasets()
    test_x, test_a, test_b = datasets.test_arrays
    model = build_model()
    if PATHS.pcgrad_weights.exists():
        model.load_weights(PATHS.pcgrad_weights)
    else:
        st.warning("PCGrad weights not found. Showing the randomly initialized model representation.")

    features = test_x[:sample_size]
    labels = test_a[:sample_size] if color_choice == "Task A" else test_b[:sample_size]
    representations = _get_shared_representations(model, features)
    reduced = _reduce_embeddings(representations)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    scatter = ax.scatter(reduced[:, 0], reduced[:, 1], c=labels, cmap="viridis", s=24, alpha=0.9)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title(f"Shared representation colored by {color_choice}")
    plt.colorbar(scatter, ax=ax, label=f"{color_choice} label")
    st.pyplot(fig, clear_figure=True)

    st.subheader("Final Metrics")
    if final_metrics:
        st.json(final_metrics)
    else:
        st.info("Run both training scripts to generate results/final_metrics.json.")


if __name__ == "__main__":
    main()
