import streamlit as st
import pandas as pd
import os
import shutil
import json
import matplotlib.pyplot as plt
import seaborn as sns
from engine import PublicHealthMLEngine

# Config
st.set_page_config(page_title="Public Health AI-RAG", layout="wide", page_icon="📈")
DATA_DIR, STORAGE_DIR = "./data", "./storage"
GROQ_API_KEY = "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"

for d in [DATA_DIR, STORAGE_DIR]:
    if not os.path.exists(d): os.makedirs(d)


@st.cache_resource
def get_engine():
    e = PublicHealthMLEngine(api_key=GROQ_API_KEY)
    e.load()
    return e


def parse_viz_request(text):
    try:
        if "```json" in text:
            json_str = text.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
    except:
        return None
    return None


def render_chart(viz_config, engine):
    """High-fidelity multi-library chart renderer."""
    key = viz_config.get("data_key", "").lower()
    sec_key = viz_config.get("secondary_key", "").lower()
    v_type = viz_config.get("type", "bar")

    fig, ax = plt.subplots(figsize=(10, 6))
    plt.xticks(rotation=45)

    if v_type == "bar" or v_type == "pie":
        stats = engine.global_stats.get("categorical", {}).get(key)
        if stats:
            labels, values = list(stats.keys()), list(stats.values())
            if v_type == "pie":
                ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=140, colors=sns.color_palette("pastel"))
            else:
                sns.barplot(x=labels, y=values, ax=ax, palette="viridis")
            ax.set_title(f"Comparison: {key.upper()}")
            return fig

    elif v_type == "hist":
        if engine.full_data is not None and key in engine.full_data.columns:
            sns.histplot(engine.full_data[key], kde=True, ax=ax, color="skyblue")
            ax.set_title(f"Distribution of {key.upper()}")
            return fig

    elif v_type == "scatter":
        if engine.full_data is not None and key in engine.full_data.columns and sec_key in engine.full_data.columns:
            sns.scatterplot(data=engine.full_data, x=key, y=sec_key, ax=ax,
                            hue="stroke" if "stroke" in engine.full_data.columns else None)
            ax.set_title(f"Correlation: {key.upper()} vs {sec_key.upper()}")
            return fig

    elif v_type == "line":
        if engine.full_data is not None and key in engine.full_data.columns:
            sns.lineplot(data=engine.full_data, x=engine.full_data.index, y=key, ax=ax)
            ax.set_title(f"Trend: {key.upper()} Progression")
            return fig

    return None


def main():
    st.title("🛡️ Advanced Public Health Intelligence")
    engine = get_engine()

    with st.sidebar:
        st.header("🎛️ App Controls")
        mode = st.radio("Navigation", ["Intelligence Portal", "Knowledge Management"])
        st.divider()

        # New Visual toggle feature
        enable_viz = st.toggle("🎨 Enable Visual Analytics", value=True)

        st.divider()
        if engine.matrix is not None:
            st.success(f"Index Ready: {len(engine.corpus)} Rows")
            st.info(f"Loaded Features: {engine.matrix.shape[1]}")
        else:
            st.warning("Index Offline")

    if mode == "Intelligence Portal":
        if engine.matrix is None:
            st.info("Please upload data in 'Knowledge Management' to begin.")
        else:
            q = st.text_input("Consult Dataset:", placeholder="e.g. show a scatter plot of bmi vs avg_glucose_level")

            # Dynamic Record Counting in Button Message
            total_records = len(engine.corpus)
            btn_label = f"Generate Comprehensive Analysis ({total_records} records)"

            if st.button(btn_label) and q:
                with st.spinner(f"Analyzing {total_records} records..."):
                    ans, sources = engine.generate_response(q)
                    viz_config = parse_viz_request(ans)
                    clean_ans = ans.split("```json")[0].strip()

                    if enable_viz and viz_config and viz_config.get("visualize"):
                        c1, c2 = st.columns([1, 1.2])
                        with c1:
                            st.markdown("### 🤖 Clinical Summary")
                            st.info(clean_ans)
                        with c2:
                            st.markdown("### 📊 Dataset Visualization")
                            fig = render_chart(viz_config, engine)
                            if fig:
                                st.pyplot(fig)
                            else:
                                st.warning("Selected columns or data types don't support this chart.")
                    else:
                        st.markdown("### 🤖 Clinical Summary")
                        st.info(clean_ans)

                    if sources:
                        with st.expander("Evidence Sources"):
                            for s in sources:
                                st.write(f"Source: {s['source']} | Score: {s['score']:.2f}")
                                st.code(s['text'])

    elif mode == "Knowledge Management":
        st.header("📂 Data Ingestion")
        files = st.file_uploader("Upload CSV/TXT", accept_multiple_files=True)
        if st.button("🚀 Process Full Dataset") and files:
            docs, names, all_dfs = [], [], []
            for f in files:
                if f.name.endswith('.csv'):
                    df = pd.read_csv(f)
                    all_dfs.append(df)
                    df.columns = [str(c).lower().strip() for c in df.columns]
                    for _, row in df.iterrows():
                        docs.append(" | ".join([f"{c}: {v}" for c, v in row.items()]))
                        names.append(f.name)
                else:
                    docs.append(f.read().decode())
                    names.append(f.name)

            if all_dfs:
                full_df = pd.concat(all_dfs)
                with st.spinner(f"Synchronizing {len(full_df)} records..."):
                    engine.fit(docs, names, df_context=full_df)
                    st.cache_resource.clear()
                    st.success("Training complete. System is now fully data-aware.")
                    st.rerun()

        if st.button("🗑️ Reset System"):
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            shutil.rmtree(STORAGE_DIR, ignore_errors=True)
            st.cache_resource.clear()
            st.rerun()


if __name__ == "__main__":
    main()