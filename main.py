import streamlit as st
import pandas as pd
import os
import shutil
import json
import matplotlib.pyplot as plt
import seaborn as sns
from engine import GeneralRAGEngine
import pypdf

# Config
st.set_page_config(page_title="AI Powered RAG Framework", layout="wide", page_icon="🛡️")
DATA_DIR, STORAGE_DIR = "./data", "./storage"

for d in [DATA_DIR, STORAGE_DIR]:
    if not os.path.exists(d): os.makedirs(d)


@st.cache_resource
def get_engine():
    e = GeneralRAGEngine()
    e.load()
    return e


def extract_pdf_text(file):
    try:
        reader = pypdf.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        return f"Error reading PDF: {e}"


def main():
    st.title("🛡️ AI Powered RAG Framework - Easy Retrieval!")
    engine = get_engine()

    with st.sidebar:
        st.header("Control Panel")
        mode = st.radio("Navigation", ["Intelligence Analysis", "Knowledge Hub"])
        st.divider()
        if engine.corpus:
            st.success(f"System Ready: {len(engine.corpus)} Data Chunks Sync'd")
        else:
            st.warning("System Status: Awaiting Data Sync")

    if mode == "Intelligence Analysis":
        if not engine.corpus:
            st.info("👋 Welcome. Please navigate to 'Knowledge Hub' to synchronize your CSV, PDF, or TXT data sources.")
        else:
            query = st.text_input("Consult RAG Framework:",
                                  placeholder="e.g., 'Countries whose WHO region is South-East Asia' or 'Summarize the PDF'...")

            if st.button("Generate Intelligence Output") and query:
                with st.spinner("Executing multi-record query..."):
                    ans, sources = engine.generate_response(query)
                    st.markdown("### 🤖 Engine Response")
                    st.info(ans)

                    if sources:
                        with st.expander("Contextual Proofs (Retrieved Chunks)"):
                            for s in sources:
                                st.markdown(f"**Source: {s['source']}**")
                                st.code(s['text'][:600] + "...")

    elif mode == "Knowledge Hub":
        st.header("Knowledge Base Synchronization")
        uploaded_files = st.file_uploader("Upload Data Sources (CSV, PDF, TXT)", type=["csv", "pdf", "txt"],
                                          accept_multiple_files=True)

        if st.button("🚀 Synchronize Framework Assets") and uploaded_files:
            docs, names, dfs = [], [], []
            for f in uploaded_files:
                if f.name.endswith('.csv'):
                    df = pd.read_csv(f)
                    dfs.append(df)
                    df_str = df.astype(str)
                    for _, row in df_str.iterrows():
                        docs.append(" | ".join([f"{c}: {v}" for c, v in row.to_dict().items()]))
                        names.append(f.name)
                elif f.name.endswith('.pdf'):
                    text = extract_pdf_text(f)
                    chunks = [text[i:i + 1500] for i in range(0, len(text), 1500)]
                    docs.extend(chunks)
                    names.extend([f.name] * len(chunks))
                elif f.name.endswith('.txt'):
                    text = f.read().decode('utf-8')
                    chunks = [text[i:i + 1500] for i in range(0, len(text), 1500)]
                    docs.extend(chunks)
                    names.extend([f.name] * len(chunks))

            if docs:
                full_df = pd.concat(dfs) if dfs else None
                with st.spinner("Encoding framework assets..."):
                    engine.fit(docs, names, df_context=full_df)
                    st.cache_resource.clear()
                    st.success("Framework synchronization complete.")
                    st.rerun()

        if st.button("🗑️ Purge Framework Memory"):
            shutil.rmtree(DATA_DIR, ignore_errors=True)
            shutil.rmtree(STORAGE_DIR, ignore_errors=True)
            st.cache_resource.clear()
            st.rerun()


if __name__ == "__main__":
    main()