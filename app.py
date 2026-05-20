#app.py

import os
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Page config

st.set_page_config(
    page_title="MTL Gradient Surgery",
    page_icon="⚗️",
    layout="wide",
)

RESULTS_DIR = os.getenv("RESULTS_DIR", "results")
MODELS_DIR  = os.getenv("MODELS_DIR",  "models")

# Helpers

def load_csv(filename: str) -> pd.DataFrame | None:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    try:
        df = pd.read_csv(path)
        return df if not df.empty else None
    except Exception:
        return None


def load_json(filename: str) -> dict | None:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def placeholder_notice(msg: str):
    st.info(f"📭  {msg}", icon="ℹ️")

# Header

st.title("⚗️  MTL Gradient Surgery — Monitoring Dashboard")
st.markdown(
    "Training runs automatically via Docker. "
    "All results are loaded from the `results/` directory."
)


# Tabs

tab1, tab2, tab3 = st.tabs(
    ["🔬 Gradient Conflict Monitor", "📊 Performance Dashboard", "🗺️ Representation Inspector"]
)


# TAB 1 — Gradient Conflict Monitor

with tab1:
    st.header("Gradient Conflict Monitor")
    st.markdown(
        """
        Cosine similarity between the **Task-A** and **Task-B** gradient vectors
        at the shared backbone, logged at every training step.

        * **Value > 0** → gradients point in a compatible direction ✅
        * **Value < 0** → gradients conflict — PCGrad projects them 🔴
        """
    )

    # Inject data-testid via a container trick
    conflict_container = st.container()
    # Streamlit doesn't expose data-testid natively; inject via markdown hack
    st.markdown(
        '<div data-testid="gradient-conflict-monitor"></div>',
        unsafe_allow_html=True,
    )

    with conflict_container:
        conflict_df = load_csv("gradient_conflict.csv")

        if conflict_df is None:
            placeholder_notice(
                "gradient_conflict.csv not found. Run `python train_pcgrad.py` first."
            )
        else:
            # Rolling average for readability
            window = max(1, len(conflict_df) // 50)
            conflict_df["rolling_avg"] = (
                conflict_df["cosine_similarity"].rolling(window, min_periods=1).mean()
            )

            fig = go.Figure()

            # Raw values (faint)
            fig.add_trace(go.Scatter(
                x=conflict_df["step"],
                y=conflict_df["cosine_similarity"],
                mode="lines",
                name="Raw cosine sim",
                line=dict(color="rgba(100,160,255,0.3)", width=1),
            ))

            # Rolling average
            fig.add_trace(go.Scatter(
                x=conflict_df["step"],
                y=conflict_df["rolling_avg"],
                mode="lines",
                name=f"Rolling avg (w={window})",
                line=dict(color="#4CA1FF", width=2),
            ))

            # Conflict regions (cosine_sim < 0) highlighted
            conflict_mask = conflict_df["cosine_similarity"] < 0
            if conflict_mask.any():
                fig.add_trace(go.Scatter(
                    x=conflict_df.loc[conflict_mask, "step"],
                    y=conflict_df.loc[conflict_mask, "cosine_similarity"],
                    mode="markers",
                    name="Conflict (< 0)",
                    marker=dict(color="red", size=3, symbol="circle"),
                ))

            # Zero line
            fig.add_hline(
                y=0, line_dash="dash", line_color="orange",
                annotation_text="Conflict threshold (0)",
                annotation_position="bottom right",
            )

            fig.update_layout(
                title="Gradient Cosine Similarity Over Training Steps",
                xaxis_title="Global Step",
                yaxis_title="Cosine Similarity",
                legend=dict(orientation="h", y=-0.2),
                height=420,
                template="plotly_dark",
            )

            st.plotly_chart(fig, use_container_width=True)

            # Summary stats
            n_conflict = int(conflict_mask.sum())
            pct = n_conflict / len(conflict_df) * 100
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Steps",      len(conflict_df))
            col2.metric("Conflict Steps",   n_conflict)
            col3.metric("Conflict Rate",    f"{pct:.1f}%")

# TAB 2 — Performance Dashboard
with tab2:
    st.header("Performance Dashboard")
    st.markdown(
        "Validation **accuracy** and **F1-score** per task, comparing "
        "the naive Baseline against PCGrad — epoch by epoch."
    )

    st.markdown(
        '<div data-testid="performance-dashboard"></div>',
        unsafe_allow_html=True,
    )

    baseline_df = load_csv("baseline_metrics.csv")
    pcgrad_df   = load_csv("pcgrad_metrics.csv")
    final_json  = load_json("final_metrics.json")

    if baseline_df is None and pcgrad_df is None:
        placeholder_notice(
            "No metrics found. Run train_baseline.py and train_pcgrad.py first."
        )
    else:
        # Line charts 
        for task, label in [("a", "Task A"), ("b", "Task B")]:
            st.subheader(f"📌 {label}")
            col_acc, col_f1 = st.columns(2)

            for col, metric, ylabel in [
                (col_acc, "val_acc",  "Accuracy"),
                (col_f1,  "val_f1",   "F1-Score"),
            ]:
                col_key = f"{metric}_{task}"
                fig = go.Figure()

                if baseline_df is not None and col_key in baseline_df.columns:
                    fig.add_trace(go.Scatter(
                        x=baseline_df["epoch"], y=baseline_df[col_key],
                        mode="lines+markers", name="Baseline",
                        line=dict(color="#FF6B6B", width=2),
                    ))

                if pcgrad_df is not None and col_key in pcgrad_df.columns:
                    fig.add_trace(go.Scatter(
                        x=pcgrad_df["epoch"], y=pcgrad_df[col_key],
                        mode="lines+markers", name="PCGrad",
                        line=dict(color="#4ECDC4", width=2),
                    ))

                fig.update_layout(
                    title=f"{label} — {ylabel}",
                    xaxis_title="Epoch",
                    yaxis_title=ylabel,
                    yaxis=dict(range=[0, 1]),
                    height=300,
                    template="plotly_dark",
                    legend=dict(orientation="h", y=-0.3),
                    margin=dict(l=30, r=10, t=40, b=30),
                )
                col.plotly_chart(fig, use_container_width=True)

        # Final metrics table 
        if final_json:
            st.subheader("📋 Final Validation Metrics")

            rows = []
            for model_name in ["baseline", "pcgrad"]:
                if model_name not in final_json:
                    continue
                for task_key, task_label in [("task_a", "Task A"), ("task_b", "Task B")]:
                    m = final_json[model_name].get(task_key, {})
                    rows.append({
                        "Model":    model_name.capitalize(),
                        "Task":     task_label,
                        "Accuracy": f"{m.get('accuracy', '-'):.4f}" if isinstance(m.get('accuracy'), float) else "-",
                        "F1-Score": f"{m.get('f1_score', '-'):.4f}"  if isinstance(m.get('f1_score'), float)  else "-",
                    })

            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

                # % improvement
                if (
                    "baseline" in final_json and "pcgrad" in final_json
                ):
                    for task_key, task_label in [("task_a", "Task A"), ("task_b", "Task B")]:
                        b_acc = final_json["baseline"].get(task_key, {}).get("accuracy")
                        p_acc = final_json["pcgrad"].get(task_key, {}).get("accuracy")
                        if b_acc and p_acc and b_acc > 0:
                            pct = (p_acc - b_acc) / b_acc * 100
                            arrow = "⬆️" if pct > 0 else "⬇️"
                            st.write(
                                f"{arrow} **{task_label}** accuracy improvement: "
                                f"`{pct:+.2f}%`  "
                                f"({b_acc:.4f} → {p_acc:.4f})"
                            )

# TAB 3 — Representation Inspector (UMAP)

with tab3:
    st.header("Shared Representation Inspector")
    st.markdown(
        """
        UMAP projection of the **shared backbone embeddings** for a sample of
        test data.  Points are coloured by each task's ground-truth label.

        A well-structured shared space should show clear clusters for **both**
        tasks — evidence that the backbone learned a compatible representation.
        """
    )

    st.markdown(
        '<div data-testid="representation-inspector"></div>',
        unsafe_allow_html=True,
    )

    # Model selector
    model_choice = st.radio(
        "Select model weights to inspect:",
        ["PCGrad", "Baseline"],
        horizontal=True,
    )

    run_umap = st.button("▶  Generate UMAP Projection", type="primary")

    if run_umap:
        weights_path = os.path.join(
            MODELS_DIR,
            "pcgrad" if model_choice == "PCGrad" else "baseline",
            "weights",
        )

        if not os.path.exists(weights_path + ".index"):
            st.error(
                f"Model weights not found at `{weights_path}`. "
                "Please run the corresponding training script first."
            )
        else:
            with st.spinner("Loading model and computing embeddings …"):
                try:
                    import tensorflow as tf
                    from model import MTLModel
                    from data_utils import make_synthetic_dataset

                    N_UMAP_SAMPLES = 2000
                    N_FEATURES     = 20

                    mdl = MTLModel(input_dim=N_FEATURES)
                    # Warm up weights
                    mdl(tf.zeros((1, N_FEATURES)), training=False)
                    mdl.load_weights(weights_path)

                    X, y_a, y_b = make_synthetic_dataset(
                        n_samples=N_UMAP_SAMPLES,
                        n_features=N_FEATURES,
                        random_seed=99,
                    )
                    embeddings = mdl.backbone(X, training=False).numpy()
                    y_a_flat   = y_a.flatten().astype(int)
                    y_b_flat   = y_b.flatten().astype(int)

                except Exception as e:
                    st.error(f"Error loading model: {e}")
                    st.stop()

            with st.spinner("Running UMAP (this may take ~30 s) …"):
                try:
                    import umap
                    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15)
                    proj    = reducer.fit_transform(embeddings)

                except Exception as e:
                    st.warning(f"UMAP failed ({e}). Falling back to PCA …")
                    from sklearn.decomposition import PCA
                    proj = PCA(n_components=2, random_state=42).fit_transform(embeddings)

            umap_df = pd.DataFrame({
                "x":      proj[:, 0],
                "y":      proj[:, 1],
                "Task_A": y_a_flat.astype(str),
                "Task_B": y_b_flat.astype(str),
            })

            col_a, col_b = st.columns(2)

            with col_a:
                fig_a = px.scatter(
                    umap_df, x="x", y="y", color="Task_A",
                    title=f"Coloured by Task A ({model_choice})",
                    color_discrete_map={"0": "#FF6B6B", "1": "#4ECDC4"},
                    labels={"Task_A": "Task A label"},
                    opacity=0.7,
                    template="plotly_dark",
                )
                fig_a.update_traces(marker=dict(size=4))
                fig_a.update_layout(height=450, legend_title_text="Task A")
                st.plotly_chart(fig_a, use_container_width=True)

            with col_b:
                fig_b = px.scatter(
                    umap_df, x="x", y="y", color="Task_B",
                    title=f"Coloured by Task B ({model_choice})",
                    color_discrete_map={"0": "#FFA07A", "1": "#9370DB"},
                    labels={"Task_B": "Task B label"},
                    opacity=0.7,
                    template="plotly_dark",
                )
                fig_b.update_traces(marker=dict(size=4))
                fig_b.update_layout(height=450, legend_title_text="Task B")
                st.plotly_chart(fig_b, use_container_width=True)

            st.success(
                f"UMAP projection complete — {N_UMAP_SAMPLES} points, "
                f"embeddings dim={embeddings.shape[1]}"
            )
    else:
        st.info(
            "Click the button above to generate the UMAP projection. "
            "Make sure at least one training script has been run first.",
            icon="ℹ️",
        )


# Footer

st.divider()
st.caption(
    "MTL Gradient Surgery | PCGrad: Yu et al., 2020 "
    "(https://arxiv.org/abs/2001.06782)"
)
