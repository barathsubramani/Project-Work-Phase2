import os
import pickle
import re
import json
import numpy as np
import pandas as pd
from groq import Groq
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

        self.client = Groq(api_key=api_key)
        self.model_name = "llama-3.3-70b-versatile"

        self.corpus = []
        self.metadata = []
        self.matrix = None
        self.global_stats = {}
        self.full_data = None

    def generate_global_stats(self, df: pd.DataFrame):
        """Generates a deep statistical profile of the uploaded dataset."""
        self.full_data = df
        stats_dict = {
            "total_population": len(df),
            "categorical": {},
            "numerical": {}
        }

        for col in df.columns:
            col_name = col.strip().lower()
            if df[col].dtype == object or df[col].dtype.name == 'category':
                # Limit dictionary size to top 20 categories to save prompt space
                stats_dict["categorical"][col_name] = df[col].value_counts().head(20).to_dict()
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
                        "min": float(df[col].min()),
                        "raw_data": df[col].dropna().tolist()[:500]  # Used locally in app, stripped in prompt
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
                "gs": self.global_stats,
                "fd": self.full_data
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
                    self.full_data = data.get("fd", None)
                return True
            except:
                return False
        return False

    def retrieve(self, query: str, top_k: int = 15):
        # Reduced top_k from 30 to 15 to significantly lower request size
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
            if final_score > 0.05 or any(k in text for k in keywords):
                results.append({"text": text, "source": self.metadata[i], "score": max(final_score, 0.001)})
        return sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

    def generate_response(self, query: str):
        context = self.retrieve(query)
        # Truncate context snippets to 200 chars to save tokens
        context_str = "\n".join([f"[{c['source']}]: {c['text'][:200]}..." for c in context])

        # Strip large raw_data arrays from the numerical stats before sending to AI
        clean_stats = {
            "total_population": self.global_stats.get("total_population", 0),
            "categorical": self.global_stats.get("categorical", {}),
            "numerical": {k: {sk: sv for sk, sv in v.items() if sk != 'raw_data'}
                          for k, v in self.global_stats.get("numerical", {}).items()}
        }

        stats_summary = json.dumps(clean_stats, indent=1)

        system_prompt = f"""
        You are a Public Health Data Analyst.
        GLOBAL STATS: {stats_summary}
        LOCAL SAMPLES: {context_str}

        INSTRUCTIONS:
        1. Use GLOBAL STATS for totals.
        2. Use LOCAL SAMPLES for detail.
        3. For visuals, append JSON: {{"visualize": true, "type": "bar|pie|hist|scatter|line", "data_key": "column1"}}
        """

        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": query}],
                temperature=0.1,
                max_tokens=600  # Reduced from 1024 to save output tokens
            )
            return completion.choices[0].message.content, context
        except Exception as e:
            return f"Error: {str(e)}", []