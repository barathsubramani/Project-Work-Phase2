import os
import pickle
import re
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class PublicHealthMLEngine:
    def __init__(self, model_dir: str = "./storage"):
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

    def generate_global_stats(self, df: pd.DataFrame):
        self.full_data = df
        stats_dict = {
            "total_population": len(df),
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
                        "Positive": int(df[col].sum()),
                        "Negative": int(len(df) - df[col].sum())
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
        if not documents: return
        self.corpus = [str(d).lower() for d in documents]
        self.metadata = filenames
        self.matrix = self.vectorizer.fit_transform(self.corpus)
        if df_context is not None:
            self.generate_global_stats(df_context)
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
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
        if self.matrix is None or not self.corpus: return []
        q_vec = self.vectorizer.transform([query.lower()])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        results = []
        for i, score in enumerate(sims):
            if score > 0:
                results.append({"text": self.corpus[i], "source": self.metadata[i], "score": float(score)})
        return sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

    def _execute_sql_logic(self, query: str):
        """Perform SQL-like filtering on the dataframe based on query conditions."""
        if self.full_data is None: return None, ""

        df = self.full_data.copy()
        q = query.lower()
        conditions = []

        # 1. Identify filtering conditions (Numerical supporting both Integers and Decimals)
        # Updated Regex to capture floating point numbers (\d+\.?\d*)
        num_patterns = re.findall(
            r'(\w+)\s+(is|is not|above|below|greater than|less than|over|under|equal to)\s+(\d+\.?\d*)', q)

        for col_name, op, val in num_patterns:
            target_col = next((c for c in df.columns if c.lower() in col_name), None)
            if target_col and pd.api.types.is_numeric_dtype(df[target_col]):
                val = float(val)
                if op in ["above", "greater than", "over"]:
                    df = df[df[target_col] > val]
                elif op in ["below", "less than", "under"]:
                    df = df[df[target_col] < val]
                elif op in ["equal to", "is"]:
                    # Use a small epsilon for float equality to handle precision issues
                    if df[target_col].dtype == float:
                        df = df[np.isclose(df[target_col], val, atol=0.01)]
                    else:
                        df = df[df[target_col] == val]
                conditions.append(f"{target_col} {op} {val}")

        # 2. Identify clinical status (Binary/Categorical)
        if "heart disease" in q:
            col = next((c for c in df.columns if "heart" in c.lower()), None)
            if col:
                df = df[df[col] == 1]
                conditions.append("Heart Disease: Positive")
        if "stroke" in q and not "how many" in q:
            col = next((c for c in df.columns if "stroke" in c.lower()), None)
            if col:
                df = df[df[col] == 1]
                conditions.append("Stroke Status: Positive")

        # 3. Identify identifiers to return
        id_col = next((c for c in df.columns if c.lower() in ["id", "country", "name", "region"]), df.columns[0])

        if len(df) == len(self.full_data): return None, ""  # No specific filter applied
        return df, f"Filter Applied: {' AND '.join(conditions)} | Resulting IDs/Names found in column: {id_col}"

    def generate_response(self, query: str):
        """Unified RAG + SQL Engine."""
        q_lower = query.lower()

        # Attempt SQL Filtering first for specific person/ID requests
        filtered_df, filter_msg = self._execute_sql_logic(query)

        if filtered_df is not None:
            id_col = next((c for c in filtered_df.columns if c.lower() in ["id", "country", "name", "region"]),
                          filtered_df.columns[0])
            ids = filtered_df[id_col].astype(str).tolist()
            count = len(ids)

            if count == 0:
                ans = f"No records found matching the conditions: {filter_msg}."
            elif count > 50:
                ans = f"Found **{count}** records matching your criteria. Top results from column '{id_col}':\n\n" + ", ".join(
                    ids[:50]) + "... (and more)"
            else:
                ans = f"Found **{count}** records matching your criteria. List of {id_col}s:\n\n" + ", ".join(ids)

            # Allow visualization on the filtered subset
            viz_config = None
            if any(x in q_lower for x in ["distribution", "compare", "chart"]):
                viz_config = {"visualize": True, "type": "bar", "data_key": id_col}
                ans += f"\n\n```json\n{json.dumps(viz_config)}\n```"

            return f"**System Query Result**\n{filter_msg}\n\n{ans}", []

        # Fallback to standard Statistical/Keyword RAG for broad queries
        context = self.retrieve(query)
        response_parts = []
        viz_config = None

        if any(x in q_lower for x in ["total", "count", "how many"]):
            pop = self.global_stats.get("total_population", 0)
            response_parts.append(f"Global Data Analysis: **{pop:,}** records processed.")

        # Logic for mapping columns to distributions
        for col in self.global_stats.get("columns", []):
            if col.lower() in q_lower:
                if col in self.global_stats["categorical"]:
                    dist = self.global_stats["categorical"][col]
                    response_parts.append(f"\n### {col} Breakdown")
                    for k, v in list(dist.items())[:10]: response_parts.append(f"- {k}: {v:,}")
                elif col in self.global_stats["numerical"]:
                    stats = self.global_stats["numerical"][col]
                    response_parts.append(
                        f"\n### {col} Metrics\n- Average: {stats['average']:,.2f}\n- Max: {stats['max']:,}")

        if any(x in q_lower for x in ["compare", "distribution", "chart", "plot"]):
            target = next((c for c in self.global_stats.get("columns", []) if c.lower() in q_lower),
                          self.global_stats.get("columns", [None])[0])
            if target: viz_config = {"visualize": True, "type": "pie" if "pie" in q_lower else "bar",
                                     "data_key": target}

        ans = "\n".join(
            response_parts) if response_parts else "Analytical insight generated. Please check the clinical evidence below."
        if viz_config: ans += f"\n\n```json\n{json.dumps(viz_config)}\n```"
        return ans, context