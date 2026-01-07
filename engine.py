import os
import pickle
import re
import json
import numpy as np
import pandas as pd
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class PublicHealthMLEngine:
    def __init__(self, api_key: str, model_dir: str = "./storage"):
        self.model_dir = model_dir
        self.vectorizer = TfidfVectorizer(
            token_pattern=r'(?u)\b\w+\b',
            ngram_range=(1, 1),
            lowercase=True,
            stop_words=None
        )

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.5-flash-preview-09-2025')

        self.corpus = []
        self.metadata = []
        self.matrix = None
        self.global_stats = {}

    def generate_global_stats(self, df: pd.DataFrame):
        """
        Calculates frequencies and averages, storing them as a dictionary
        for both the LLM and the Visualization engine.
        """
        stats_dict = {
            "total_population": len(df),
            "categorical": {},
            "numerical": {}
        }

        for col in df.columns:
            col_name = col.strip().lower()

            if df[col].dtype == object or df[col].dtype.name == 'category':
                stats_dict["categorical"][col_name] = df[col].value_counts().to_dict()

            elif df[col].dtype in [np.int64, np.float64]:
                unique_vals = set(df[col].dropna().unique())
                if unique_vals.issubset({0, 1}):
                    stats_dict["categorical"][col_name] = {
                        "positive": int(df[col].sum()),
                        "negative": int(len(df) - df[col].sum())
                    }
                else:
                    stats_dict["numerical"][col_name] = {
                        "average": float(df[col].mean()),
                        "max": float(df[col].max()),
                        "min": float(df[col].min())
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
            pickle.dump({
                "v": self.vectorizer,
                "c": self.corpus,
                "m": self.metadata,
                "mx": self.matrix,
                "gs": self.global_stats
            }, f)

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
                return True
            except:
                return False
        return False

    def retrieve(self, query: str, top_k: int = 30):
        if self.matrix is None or not self.corpus: return []
        q_clean = query.lower().strip()
        keywords = [w for w in re.split(r'\W+', q_clean) if len(w) > 0]
        q_vec = self.vectorizer.transform([q_clean])
        sims = cosine_similarity(q_vec, self.matrix).flatten()

        results = []
        for i, text in enumerate(self.corpus):
            math_score = float(sims[i])
            matches = sum(1 for kw in keywords if kw in text)
            literal_score = matches / max(len(keywords), 1)
            final_score = (math_score * 0.3) + (literal_score * 0.7)
            if final_score > 0 or any(k in text for k in keywords):
                results.append({"text": text, "source": self.metadata[i], "score": max(final_score, 0.001)})
        return sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

    def generate_response(self, query: str):
        context = self.retrieve(query)
        context_str = "\n".join([f"[{c['source']}]: {c['text']}" for c in context])

        # Convert stats dict to readable string for prompt
        stats_summary = json.dumps(self.global_stats, indent=2)

        prompt = f"""
        INSTRUCTION: Answer the query directly.
        If the user asks for a comparison, count, or distribution that can be visualized, 
        you MUST include a JSON block at the end of your response following this schema:
        ```json
        {{"visualize": true, "type": "bar|pie", "data_key": "column_name"}}
        ```

        GLOBAL DATASET AGGREGATES:
        {stats_summary}

        LOCAL EVIDENCE:
        {context_str}

        QUERY: {query}
        """

        try:
            res = self.model.generate_content(prompt)
            return res.text, context
        except Exception as e:
            return f"Error: {str(e)}", []