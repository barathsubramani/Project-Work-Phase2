import os
import pickle
import re
import json
import time
import requests
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure essential NLP data is available
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except:
    pass


class GeneralRAGEngine:
    def __init__(self, api_key: str = "", model_dir: str = "./storage"):
        self.api_key = api_key
        self.model_dir = model_dir
        self.vectorizer = TfidfVectorizer(
            token_pattern=r'(?u)\b\w+\b',
            ngram_range=(1, 1),
            lowercase=True,
            stop_words=None
        )
        self.corpus = []
        self.metadata = []
        self.matrix = None
        self.global_stats = {}
        self.full_data = None
        try:
            self.stop_words = set(stopwords.words('english'))
        except:
            self.stop_words = set()

    def generate_global_stats(self, df: pd.DataFrame):
        """Generates statistical profile for structured data analysis."""
        self.full_data = df
        stats_dict = {
            "total_records": len(df),
            "categorical": {},
            "numerical": {},
            "columns": list(df.columns)
        }

        for col in df.columns:
            if df[col].dtype == object or df[col].dtype.name == 'category':
                stats_dict["categorical"][col] = df[col].value_counts().to_dict()
            elif df[col].dtype in [np.int64, np.float64]:
                unique_vals = set(df[col].dropna().unique())
                if unique_vals.issubset({0, 1}):
                    stats_dict["categorical"][col] = {
                        "Positive/True/1": int(df[col].sum()),
                        "Negative/False/0": int(len(df) - df[col].sum())
                    }
                else:
                    stats_dict["numerical"][col] = {
                        "average": float(df[col].mean()),
                        "max": float(df[col].max()),
                        "min": float(df[col].min()),
                        "sum": float(df[col].sum())
                    }
        self.global_stats = stats_dict

    def fit(self, documents: list, filenames: list, df_context: pd.DataFrame = None):
        """Indexes documents and structured data for retrieval."""
        if not documents: return
        self.corpus = [str(d).lower() for d in documents]
        self.metadata = filenames
        self.matrix = self.vectorizer.fit_transform(self.corpus)
        if df_context is not None:
            self.generate_global_stats(df_context)
        else:
            self.global_stats = {"total_records": 0, "columns": []}
            self.full_data = None

        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        with open(os.path.join(self.model_dir, "engine.pkl"), "wb") as f:
            pickle.dump({
                "v": self.vectorizer,
                "c": self.corpus,
                "m": self.metadata,
                "mx": self.matrix,
                "gs": self.global_stats,
                "fd": self.full_data
            }, f)

    def load(self):
        """Loads persisted engine state."""
        path = os.path.join(self.model_dir, "engine.pkl")
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                    self.vectorizer = data["v"]
                    self.corpus = data["c"]
                    self.metadata = data["m"]
                    self.matrix = data["mx"]
                    self.global_stats = data.get("gs", {})
                    self.full_data = data.get("fd", None)
                return True
            except:
                return False
        return False

    def retrieve(self, query: str, top_k: int = 15):
        """Performs semantic retrieval based on cosine similarity."""
        if self.matrix is None or not self.corpus: return []
        q_vec = self.vectorizer.transform([query.lower()])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        results = []
        for i, score in enumerate(sims):
            if score > 0:
                results.append({"text": self.corpus[i], "source": self.metadata[i], "score": float(score)})
        return sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

    def _call_llm(self, system_prompt: str, user_prompt: str):
        """Calls GroqCloud API with exponential backoff retry logic."""
        if not self.api_key:
            return "Notice: Groq API Key not found. Please provide one in the sidebar for advanced dataset summarization and reasoning."

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.2
        }

        for i in range(5):
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=30)
                if response.status_code == 200:
                    return response.json()['choices'][0]['message']['content']
                elif response.status_code == 429:  # Rate limit
                    time.sleep(2 ** i)
                    continue
                else:
                    return f"API Error: Status {response.status_code} - {response.text}"
            except Exception as e:
                time.sleep(2 ** i)
                if i == 4:
                    return f"Connection Error: {str(e)}"
        return "Failed to connect to GroqCloud after several attempts."

    def _execute_sql_logic(self, query: str):
        """Performs precise filtering, extrema detection, and counting logic."""
        if self.full_data is None: return None, ""
        df = self.full_data.copy()
        q = query.lower()
        conditions = []
        target_val_col = None

        categorical_map = self.global_stats.get("categorical", {})
        for col, counts in categorical_map.items():
            for val in counts.keys():
                val_str = str(val).lower()
                if re.search(rf"\b{re.escape(val_str)}\b", q):
                    df = df[df[col].astype(str).str.lower() == val_str]
                    conditions.append(f"{col} == '{val}'")
                    break

        all_cols = sorted(self.full_data.columns, key=len, reverse=True)
        numerical_cols = [c for c in all_cols if c in self.global_stats.get("numerical", {})]

        for col in numerical_cols:
            if re.search(rf"\b{re.escape(col.lower())}\b", q):
                target_val_col = col
                break

        for col in numerical_cols:
            pattern = rf"\b{re.escape(col.lower())}\b\s*(?:is|has|have|equal to|:)?\s*(above|below|greater than|less than|over|under|equal to|is)?\s*(\d+\.?\d*)"
            match = re.search(pattern, q)
            if match:
                op_raw, val_str = match.groups()
                val = float(val_str)
                op = op_raw.lower() if op_raw else "is"

                if op in ["above", "greater than", "over"]:
                    df = df[df[col] > val]
                elif op in ["below", "less than", "under"]:
                    df = df[df[col] < val]
                else:
                    if df[col].dtype == float or df[col].dtype == np.float64:
                        df = df[np.isclose(df[col], val, atol=0.01)]
                    else:
                        df = df[df[col] == int(val)]
                conditions.append(f"{col} {op} {val}")

        extrema_patterns = [
            (r'(highest|maximum|max|top|most)\s+(?:of|in|for|number of)?\s*(\w+(?:\s+\w+)?)', False),
            (r'(lowest|minimum|min|bottom|least)\s+(?:of|in|for|number of)?\s*(\w+(?:\s+\w+)?)', True)
        ]
        sorted_col = None
        for pattern, ascending in extrema_patterns:
            match = re.search(pattern, q)
            if match:
                kind, col_hint = match.groups()
                target_col = next(
                    (c for c in all_cols if c.lower() in col_hint.lower() or col_hint.lower() in c.lower()), None)
                if target_col and target_col in self.global_stats.get("numerical", {}):
                    df = df.sort_values(by=target_col, ascending=ascending).head(1)
                    conditions.append(f"{target_col} is {kind}")
                    sorted_col = target_col
                    break

        id_keywords = ["id", "key", "name", "code", "index", "country", "region", "title", "label"]
        id_col = next((c for c in all_cols if any(x in c.lower() for x in id_keywords)), self.full_data.columns[0])

        if len(df) == len(self.full_data): return None, ""

        meta_info = ""
        if sorted_col:
            meta_info = f" | SortCol: {sorted_col}"
        elif target_val_col:
            meta_info = f" | TargetCol: {target_val_col}"

        return df, f"Filter: {' AND '.join(conditions)} | ID: {id_col}{meta_info}"

    def generate_response(self, query: str):
        """Unified RAG + SQL + NLP Engine with LLM Reasoning."""
        q_lower = query.lower()

        # Word count analysis remains deterministic for performance
        if any(word in q_lower for word in ["word count", "how many words"]):
            total_words = sum([len(word_tokenize(t)) for t in self.corpus])
            return f"**Word Count Analysis**\n\nTotal words: **{total_words:,}**", []

        # Structured Data Logic (Exact Lookups)
        if self.full_data is not None:
            filtered_df, filter_msg = self._execute_sql_logic(query)
            if filtered_df is not None:
                parts = filter_msg.split(" | ")
                clean_cond = parts[0]
                id_col = next((c for c in filtered_df.columns if
                               any(x in c.lower() for x in ["id", "key", "name", "code", "index", "country"])),
                              self.full_data.columns[0])

                if any(x in q_lower for x in ["how many", "count of", "number of"]):
                    count = len(filtered_df)
                    return f"**Quantitative Analysis**\n{clean_cond}\n\nThere are **{count:,}** records matching your criteria.", []

                if any(x in q_lower for x in ["entire row", "full details", "everything"]):
                    if not filtered_df.empty:
                        row_data = filtered_df.iloc[0].to_dict()
                        ans = "\n".join([f"- **{k}**: {v}" for k, v in row_data.items()])
                        return f"**Full Data Retrieval**\n{clean_cond}\n\n{ans}", []

                if "TargetCol:" in filter_msg and not filtered_df.empty:
                    t_col = filter_msg.split("TargetCol: ")[1].strip()
                    val = filtered_df.iloc[0][t_col]
                    identity = filtered_df.iloc[0][id_col]
                    return f"**Data Query Result**\n{clean_cond}\n\nThe value for **{t_col}** of **{identity}** is **{val}**.", []

                count = len(filtered_df)
                ids = filtered_df[id_col].astype(str).tolist()
                return f"**Framework Logic Result**\n{clean_cond}\n\nFound **{count}** records: " + ", ".join(
                    ids[:50]), []

        # RAG / Complex Prompting Logic using Groq LLM
        context = self.retrieve(query)
        context_text = "\n\n".join([f"Source: {c['source']}\nContent: {c['text']}" for c in context])
        stats_summary = json.dumps(self.global_stats,
                                   indent=2) if self.global_stats else "No structured data statistics available."

        system_prompt = f"""You are a highly intelligent AI-Powered RAG Framework. 
Your goal is to answer the user's query based on the provided context and dataset statistics.

DATASET STATISTICS SUMMARY:
{stats_summary}

RELEVANT CONTEXT CHUNKS:
{context_text}

INSTRUCTIONS:
1. If the user asks for a summary of the dataset, combine information from the Statistics Summary and Context Chunks.
2. If the user asks a general question, use the context to provide a grounded, factual answer.
3. Be professional, concise, and accurate. 
4. If you don't know the answer or the context is insufficient, state that clearly."""

        response = self._call_llm(system_prompt, query)
        return response, context