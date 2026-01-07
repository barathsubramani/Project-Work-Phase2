import streamlit as st
import pandas as pd
import os
import shutil
import json
import matplotlib.pyplot as plt
import seaborn as sns
from engine import PublicHealthMLEngine

# Config
st.set_page_config(page_title="Dataset Intelligence Dashboard", layout="wide", page_icon="🛡️")
DATA_DIR, STORAGE_DIR = "./data", "./storage"

for d in [DATA_DIR, STORAGE_DIR]:
    if not os.path.exists(d): os.makedirs(d)


@st.cache_resource
def get_engine():
    e = PublicHealthMLEngine()
    e.load()
    return e


def parse_viz(text):
    try:
        if "```json" in text:
            return json.loads(text.split("```json")[1].split("```")[0].strip())
    except:
        return None
    return None


def main():
    st.title("AI Powered RAG Framework - Easy Retrieval!")
    engine = get_engine()

    with st.sidebar:
        st.header("Settings")
        mode = st.radio("Navigation", ["Data Analysis", "Upload & Process"])
        st.divider()
        show_viz = st.toggle("Enable Visual Analytics", value=True)
        st.divider()
        if engine.full_data is not None:
            st.success("Database: Active")
        else:
            st.warning("Database: Offline")

    if mode == "Data Analysis":
        if engine.full_data is None:
            st.info("👋 Welcome. Please navigate to 'Upload & Process' to synchronize your healthcare datasets.")
        else:
            query = st.text_input("Consult Intelligence Engine:", placeholder="e.g. Compare total deaths by WHO Region")

            if st.button("Run Intelligence Analysis") and query:
                with st.spinner("Analyzing dataset..."):
                    ans, sources = engine.generate_response(query)
                    viz_data = parse_viz(ans)
                    clean_text = ans.split("```json")[0].strip()

                    if show_viz and viz_data:
                        col1, col2 = st.columns([1, 1.4])
                        with col1:
                            st.markdown("### 🤖 Clinical Analysis")
                            st.info(clean_text)
                        with col2:
                            st.markdown("### 📊 Automated Visualization")
                            key = viz_data.get("data_key")
                            v_type = viz_data.get("type", "bar")

                            if key in engine.full_data.columns:
                                fig, ax = plt.subplots(figsize=(10, 6))
                                # Get top 12 categories for clarity
                                data = engine.full_data[key].value_counts().head(12)

                                if v_type == "pie":
                                    ax.pie(data, labels=data.index, autopct='%1.1f%%', startangle=140,
                                           colors=sns.color_palette("viridis", len(data)))
                                else:
                                    sns.barplot(x=data.index, y=data.values, ax=ax, palette="magma")
                                    plt.xticks(rotation=45, ha='right')

                                ax.set_title(f"Global Distribution: {key}", fontsize=14, pad=15)
                                st.pyplot(fig)
                            else:
                                st.error(f"Visualization metadata error: Key '{key}' not found.")
                    else:
                        st.markdown("### 🤖 Clinical Analysis")
                        st.info(clean_ans if 'clean_ans' in locals() else clean_text)

                    if sources:
                        with st.expander("Grounded Evidence (Raw Dataset Samples)"):
                            for s in sources:
                                st.markdown(f"**Source File: {s['source']}**")
                                st.code(s['text'])

    elif mode == "Upload & Process":
        st.header("Knowledge Management")
        uploaded_files = st.file_uploader("Upload Healthcare Datasets (CSV)", accept_multiple_files=True)
        if st.button("🚀 Synchronize & Map Database") and uploaded_files:
            docs, names, dfs = [], [], []
            for f in uploaded_files:
                if f.name.endswith('.csv'):
                    df = pd.read_csv(f)
                    dfs.append(df)
                    # Convert everything to string for indexing but keep original for processing
                    df_str = df.astype(str)
                    for _, row in df_str.iterrows():
                        docs.append(" | ".join([f"{c}: {v}" for c, v in row.to_dict().items()]))
                        names.append(f.name)

            if dfs:
                full_df = pd.concat(dfs)
                with st.spinner("Mapping records for reasoning..."):
                    engine.fit(docs, names, df_context=full_df)
                    st.cache_resource.clear()
                    st.success("Synchronization complete.")
                    st.rerun()

        if st.button("🗑️ Reset All Training Data"):
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            shutil.rmtree(STORAGE_DIR, ignore_errors=True)
            st.cache_resource.clear()
            st.rerun()


if __name__ == "__main__":
    main()