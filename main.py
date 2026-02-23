import streamlit as st
import pandas as pd
import os
import shutil
import json
import matplotlib.pyplot as plt
import seaborn as sns
from engine import GeneralRAGEngine
import pypdf

st.set_page_config(page_title="AI Powered RAG Framework", layout="wide")
DATA_DIR, STORAGE_DIR = "./data", "./storage"
for d in [DATA_DIR, STORAGE_DIR]:
    if not os.path.exists(d): os.makedirs(d)

if "api_key" not in st.session_state: st.session_state.api_key = ""


@st.cache_resource
def get_engine(api_key):
    e = GeneralRAGEngine(api_key=api_key)
    e.load()
    return e


def main():
    st.title("AI Powered RAG Framework - Easy Retrieval!")
    engine = get_engine(st.session_state.api_key)

    with st.sidebar:
        st.header("Configuration")
        st.session_state.api_key = st.text_input("Groq API Key", value=st.session_state.api_key, type="password")
        st.divider()
        mode = st.radio("Navigation", ["Intelligence Analysis", "Knowledge Hub"])
        st.divider()

        status_count = len(engine.corpus) if engine.corpus else 0
        if status_count > 0:
            st.success(f"Framework Ready: {status_count} Chunks Synchronized")
        else:
            st.warning("System Status: 0 Chunks Synchronized")

    if mode == "Intelligence Analysis":
        if not engine.corpus:
            st.info("Synchronize your data in the 'Knowledge Hub' to begin.")
        else:
            query = st.text_input("Query Framework:",
                                  placeholder="Summarize / Visualize / Highest Runtime / Movies with Al Pacino...")
            if st.button("Generate Response") and query:
                with st.spinner("Analyzing intelligence output..."):
                    ans, sources = engine.generate_response(query)
                    viz_data = None
                    if "```json" in ans:
                        viz_json = ans.split("```json")[1].split("```")[0].strip()
                        viz_data = json.loads(viz_json)
                        ans = ans.split("```json")[0].strip()

                    if viz_data:
                        c1, c2 = st.columns([1, 1.2])
                        with c1:
                            st.info(ans)
                        with c2:
                            key, v_type = viz_data["data_key"], viz_data["type"]
                            if engine.full_data is not None and key in engine.full_data.columns:
                                fig, ax = plt.subplots(figsize=(8, 5))
                                counts = engine.full_data[key].value_counts().head(12)
                                if v_type == "pie":
                                    ax.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140)
                                else:
                                    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette="viridis")
                                    plt.xticks(rotation=45, ha='right')
                                ax.set_title(f"Top Categories: {key}")
                                st.pyplot(fig)
                    else:
                        st.info(ans)
                    if sources:
                        with st.expander("Contextual Sources"):
                            for s in sources: st.caption(f"Source: {s['source']}"); st.text(s['text'][:400] + "...")

    elif mode == "Knowledge Hub":
        st.header("Synchronize Assets")
        files = st.file_uploader("Upload CSV or PDF", type=["csv", "pdf"], accept_multiple_files=True)
        if st.button("Synchronize Assets") and files:
            docs, names, dfs = [], [], []
            for f in files:
                if f.name.endswith(".csv"):
                    df = pd.read_csv(f)
                    dfs.append(df)
                    for _, row in df.astype(str).iterrows():
                        docs.append(" | ".join([f"{c}: {v}" for c, v in row.to_dict().items()]))
                        names.append(f.name)
                elif f.name.endswith(".pdf"):
                    reader = pypdf.PdfReader(f)
                    text = "".join([p.extract_text() for p in reader.pages])
                    chunks = [text[i:i + 1000] for i in range(0, len(text), 1000)]
                    docs.extend(chunks);
                    names.extend([f.name] * len(chunks))
            if docs:
                engine.fit(docs, names, df_context=pd.concat(dfs) if dfs else None)
                st.cache_resource.clear()
                st.rerun()
        if st.button("Purge Framework Memory"):
            shutil.rmtree(STORAGE_DIR, ignore_errors=True)
            st.cache_resource.clear()
            st.rerun()


if __name__ == "__main__": main()