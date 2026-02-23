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

    def _normalize_name(self, name):
        """Normalizes column names for fuzzy matching (e.g. 'Country/Region' -> 'country region')."""
        return re.sub(r'[^a-zA-Z0-9\s]', ' ', str(name).lower()).strip()

    def _extract_numeric_part(self, series):
        """Extracts numerical values from mixed strings like '143 min' or '$100M'."""
        return pd.to_numeric(series.astype(str).str.replace(',', '').str.extract(r'(\d+\.?\d*)', expand=False),
                             errors='coerce')

    def generate_global_stats(self, df: pd.DataFrame):
        """Analyzes dataset schema dynamically."""
        self.full_data = df
        stats_dict = {
            "total_records": len(df),
            "categorical": {},
            "numerical": {},
            "columns": list(df.columns),
            "norm_cols": {self._normalize_name(c): c for c in df.columns},
            "primary_id": None
        }

        for col in df.columns:
            # 1. Detect Numerical / Dirty Numerical
            if df[col].dtype in [np.int64, np.float64]:
                stats_dict["numerical"][col] = {"is_dirty": False}
            else:
                cleaned = self._extract_numeric_part(df[col])
                if cleaned.notna().sum() > len(df) * 0.4:
                    stats_dict["numerical"][col] = {"is_dirty": True}

            # 2. Detect Categorical Filters
            unique_count = df[col].nunique()
            if (df[col].dtype == object or df[col].dtype.name == 'category') and unique_count < 200:
                stats_dict["categorical"][col] = df[col].astype(str).str.strip().unique().tolist()

        # 3. Detect Primary ID
        id_keywords = ["title", "name", "id", "country", "region", "series"]
        best_col = df.columns[0]
        for col in df.columns:
            if any(k in col.lower() for k in id_keywords) and df[col].nunique() > len(df) * 0.4:
                best_col = col
                break
        stats_dict["primary_id"] = best_col
        self.global_stats = stats_dict

    def fit(self, documents: list, filenames: list, df_context: pd.DataFrame = None):
        if not documents: return
        self.corpus = [str(d).lower() for d in documents]
        self.metadata = filenames
        self.matrix = self.vectorizer.fit_transform(self.corpus)
        if df_context is not None:
            self.generate_global_stats(df_context)

        if not os.path.exists(self.model_dir): os.makedirs(self.model_dir)
        with open(os.path.join(self.model_dir, "engine.pkl"), "wb") as f:
            pickle.dump(
                {"v": self.vectorizer, "c": self.corpus, "m": self.metadata, "mx": self.matrix, "gs": self.global_stats,
                 "fd": self.full_data}, f)

    def load(self):
        path = os.path.join(self.model_dir, "engine.pkl")
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                    self.vectorizer, self.corpus, self.metadata, self.matrix = data["v"], data["c"], data["m"], data[
                        "mx"]
                    self.global_stats, self.full_data = data.get("gs", {}), data.get("fd", None)
                return True
            except:
                return False
        return False

    def retrieve(self, query: str, top_k: int = 10):
        if self.matrix is None or not self.corpus: return []
        q_vec = self.vectorizer.transform([query.lower()])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        results = []
        for i, score in enumerate(sims):
            if score > 0.1:
                results.append({"text": self.corpus[i], "source": self.metadata[i], "score": float(score)})
        return sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

    def _call_llm(self, system_prompt: str, user_prompt: str):
        if not self.api_key: return "Please provide an API key in the sidebar for AI reasoning."
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "llama-3.1-70b-versatile",
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            "temperature": 0.1
        }
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=25)
            return response.json()['choices'][0]['message'][
                'content'] if response.status_code == 200 else f"Error {response.status_code}"
        except:
            return "Reasoning engine offline."

    def _execute_sql_logic(self, query: str):
        """Advanced logic for column recognition and numerical operations."""
        if self.full_data is None: return None, ""
        df = self.full_data.copy()
        q_norm = self._normalize_name(query)
        conditions, target_col, viz_config = [], None, None

        norm_map = self.global_stats.get("norm_cols", {})
        # Sort keys by length to match 'Star1' before 'Star'
        sorted_norm_keys = sorted(norm_map.keys(), key=len, reverse=True)

        # 1. Identify Explicit Columns in Query
        mentioned_cols = []
        for n_col in sorted_norm_keys:
            if re.search(rf"\b{re.escape(n_col)}\b", q_norm):
                mentioned_cols.append(norm_map[n_col])

        # 2. Filtering Logic
        cat_map = self.global_stats.get("categorical", {})
        handled_vals = set()

        # Search Phase: Priority to mentioned columns
        search_cols = mentioned_cols + [c for c in cat_map if c not in mentioned_cols]
        for col in search_cols:
            if col in cat_map:
                vals = sorted(cat_map[col], key=len, reverse=True)
                for val in vals:
                    v_low = str(val).lower().strip()
                    if v_low and v_low not in handled_vals and re.search(rf"\b{re.escape(v_low)}\b", q_norm):
                        # Verify column anchoring if column was mentioned
                        if col in mentioned_cols or not any(
                                v_low in cat_map[mc] for mc in mentioned_cols if mc in cat_map):
                            df = df[df[col].astype(str).str.lower().str.strip() == v_low]
                            conditions.append(f"{col} is {val}")
                            handled_vals.add(v_low)
                            break

        # 3. Numeric & Extrema Detection
        num_map = self.global_stats.get("numerical", {})
        for n_col in sorted_norm_keys:
            col = norm_map[n_col]
            if col in num_map:
                is_dirty = num_map[col].get("is_dirty", False)
                # Extrema: 'highest runtime', 'longest movie'
                if re.search(rf"(highest|max|longest|lowest|min|shortest)\s+{re.escape(n_col)}", q_norm):
                    asc = any(x in q_norm for x in ["lowest", "min", "shortest"])
                    t_series = self._extract_numeric_part(df[col]) if is_dirty else df[col]
                    df = df.iloc[t_series.sort_values(ascending=asc).index].head(1)
                    conditions.append(f"{col} is extreme")
                    target_col = col
                # Comparisons: 'runtime above 150', 'gross > 1000000'
                match = re.search(rf"{re.escape(n_col)}\s*(?:is|above|below|greater|less|>|<)?\s*(\d+\.?\d*)", q_norm)
                if match:
                    val = float(match.group(1))
                    t_series = self._extract_numeric_part(df[col]) if is_dirty else df[col]
                    if any(x in q_norm for x in ["above", "greater", ">"]):
                        df = df[t_series > val]
                    elif any(x in q_norm for x in ["below", "less", "<"]):
                        df = df[t_series < val]
                    else:
                        df = df[t_series == val]
                    conditions.append(f"{col} filter")

        # 4. Target Attribute & Viz Detection
        for col in mentioned_cols:
            target_col = col
            if any(x in query.lower() for x in ["chart", "plot", "visualize", "graph"]):
                viz_config = {"visualize": True, "type": "pie" if "pie" in query.lower() else "bar", "data_key": col}

        if len(df) == len(self.full_data) and not conditions and not viz_config: return None, ""

        id_col = self.global_stats.get("primary_id", df.columns[0])
        res_meta = f"ID:{id_col}|TARGET:{target_col}"
        if viz_config: res_meta += f"|VIZ:{json.dumps(viz_config)}"
        return df, res_meta

    def generate_response(self, query: str):
        """Unified response generator."""
        if self.full_data is not None:
            filtered_df, meta = self._execute_sql_logic(query)
            if filtered_df is not None:
                id_col = meta.split("ID:")[1].split("|")[0]
                t_col = meta.split("TARGET:")[1].split("|")[0]
                viz_json = meta.split("VIZ:")[1] if "VIZ:" in meta else None

                # Attribute request (Overview of Inception)
                if t_col != 'None' and len(filtered_df) == 1:
                    val, identity = filtered_df.iloc[0][t_col], filtered_df.iloc[0][id_col]
                    ans = f"**{t_col} for {identity}**\n\n{val}"
                # Count request
                elif any(x in query.lower() for x in ["how many", "count"]):
                    ans = f"There are **{len(filtered_df):,}** records matching your criteria."
                # List request
                else:
                    ids = filtered_df[id_col].astype(str).tolist()
                    ans = f"Found **{len(ids)}** records:\n" + "\n".join([f"- {i}" for i in ids[:60]])

                if viz_json: ans += f"\n\n```json\n{viz_json}\n```"
                return ans, []

        context = self.retrieve(query)
        context_text = "\n\n".join([c['text'] for c in context])
        sys_p = f"Columns: {self.global_stats.get('columns')}. Context: {context_text}"
        return self._call_llm(sys_p, query), context