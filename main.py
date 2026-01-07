import streamlit as st
import pandas as pd
import os
import shutil
import json
import matplotlib.pyplot as plt
import seaborn as sns
from engine import PublicHealthMLEngine

# Config
st.set_page_config(page_title="Public Health ML-RAG Visualizer", layout="wide", page_icon="📊")
DATA_DIR, STORAGE_DIR = "./data", "./storage"
API_KEY = "AIzaSyD-aAbQptjo0n5s7jivB_bBfoP6UsKvwpY"

for d in [DATA_DIR, STORAGE_DIR]:
    if not os.path.exists(d): os.makedirs(d)


@st.cache_resource
def get_engine():
    e = PublicHealthMLEngine(api_key=API_KEY)
    e.load()
    return e


def parse_viz_request(text):
    """Detects if the AI response contains a visualization request."""
    try:
        if "```json" in text:
            json_str = text.split("```json")[1].split("```")[0].strip()
            return json.loads(json_str)
    except:
        return None
    return None


def main():
    st.title("🛡️ AI-Powered RAG & Visualization Framework")
    engine = get_engine()

    with st.sidebar:
        mode = st.radio("Navigation", ["Intelligence Portal", "Knowledge Management"])
        st.divider()
        if engine.matrix is not None:
            st.success(f"System Ready: {len(engine.corpus)} Records")
            st.info("Visual Analytics Core: ACTIVE")
        else:
            st.warning("System Idle: No Data")

    if mode == "Intelligence Portal":
        if engine.matrix is None:
            st.info("Please upload data in 'Knowledge Management' to start.")
        else:
            q = st.text_input("Consult Health Data:", placeholder="e.g. compare male and female count")
            if st.button("Generate Analysis & Charts") and q:
                with st.spinner("Analyzing data and generating visuals..."):
                    ans, sources = engine.generate_response(q)

                    # Layout with columns if visualization is needed
                    viz_config = parse_viz_request(ans)

                    clean_ans = ans.split("```json")[0].strip()

                    if viz_config and viz_config.get("visualize"):
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            st.markdown("### 🤖 Clinical Analysis")
                            st.info(clean_ans)
                        with col2:
                            st.markdown("### 📊 Data Visualization")
                            key = viz_config.get("data_key", "").lower()
                            viz_type = viz_config.get("type", "bar")

                            stats = engine.global_stats.get("categorical", {}).get(key)
                            if stats:
                                fig, ax = plt.subplots(figsize=(8, 5))
                                labels = list(stats.keys())
                                values = list(stats.values())

                                if viz_type == "pie":
                                    ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=140,
                                           colors=sns.color_palette("viridis"))
                                    ax.set_title(f"Distribution of {key.upper()}")
                                else:
                                    sns.barplot(x=labels, y=values, ax=ax, palette="magma")
                                    ax.set_title(f"Comparison of {key.upper()} Counts")
                                    ax.set_ylabel("Number of Patients")

                                st.pyplot(fig)
                            else:
                                st.warning(f"Metadata for '{key}' not found in current index.")
                    else:
                        st.markdown("### 🤖 Clinical Analysis")
                        st.info(clean_ans)

                    if sources:
                        with st.expander("Supporting Records"):
                            for s in sources:
                                st.write(f"Source: {s['source']} | Score: {s['score']:.2f}")
                                st.code(s['text'])

    elif mode == "Knowledge Management":
        st.header("📂 Data Ingestion")
        files = st.file_uploader("Upload CSVs", accept_multiple_files=True)
        if st.button("🚀 Process & Map Visuals") and files:
            docs, names, all_dfs = [], [], []
            for f in files:
                if f.name.endswith('.csv'):
                    df = pd.read_csv(f)
                    all_dfs.append(df)
                    df_clean = df.copy()
                    df_clean.columns = [str(c).lower().strip() for c in df_clean.columns]
                    for _, row in df_clean.iterrows():
                        docs.append(" | ".join([f"{c}: {v}" for c, v in row.items()]))
                        names.append(f.name)
                else:
                    docs.append(f.read().decode())
                    names.append(f.name)

            if all_dfs:
                full_df = pd.concat(all_dfs)
                with st.spinner("Analyzing and mapping visuals..."):
                    engine.fit(docs, names, df_context=full_df)
                    st.cache_resource.clear()
                    st.success("Training complete. Visual analytics are synchronized.")
                    st.rerun()

        if st.button("🗑️ Reset System"):
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            shutil.rmtree(STORAGE_DIR, ignore_errors=True)
            st.cache_resource.clear()
            st.rerun()


if __name__ == "__main__":
    main()