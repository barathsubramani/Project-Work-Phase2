import os
import pickle
import re
import json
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
                        "Positive/True": int(df[col].sum()),
                        "Negative/False": int(len(df) - df[col].sum())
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

    def _execute_sql_logic(self, query: str):
        """Performs logical filtering, extrema detection, and targeted retrieval."""
        if self.full_data is None: return None, ""
        df = self.full_data.copy()
        q = query.lower()
        conditions = []
        target_val_col = None

        # 1. Advanced Categorical Filter (e.g., "WHO region is South-East Asia")
        # Logic: Detect "is [value]" or "[column] [value]" matches for multi-word values
        categorical_map = self.global_stats.get("categorical", {})
        for col, counts in categorical_map.items():
            col_match = col.lower() in q
            # Check unique values in this column for a match in the query
            for val in counts.keys():
                val_str = str(val).lower()
                # Use regex to find whole value matches even with special characters
                if re.search(rf"\b{re.escape(val_str)}\b", q):
                    df = df[df[col].astype(str).str.lower() == val_str]
                    conditions.append(f"{col} == '{val}'")
                    break  # One value per column filter usually

        # 2. Targeted Numerical Column Detection
        for col in self.global_stats.get("numerical", {}).keys():
            if col.lower() in q:
                target_val_col = col
                break

        # 3. Standard Numerical Comparisons (is, above, below, etc.)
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
                    if df[target_col].dtype == float:
                        df = df[np.isclose(df[target_col], val, atol=0.01)]
                    else:
                        df = df[df[target_col] == val]
                conditions.append(f"{target_col} {op} {val}")

        # 4. Extremas Detection (Highest / Lowest)
        extrema_patterns = [
            (r'(highest|maximum|max|top|most)\s+(?:of|in|for|number of)?\s*(\w+(?:\s+\w+)?)', False),
            (r'(lowest|minimum|min|bottom|least)\s+(?:of|in|for|number of)?\s*(\w+(?:\s+\w+)?)', True)
        ]
        sorted_col = None
        for pattern, ascending in extrema_patterns:
            match = re.search(pattern, q)
            if match:
                kind = match.group(1)
                col_hint = match.group(2).lower()
                target_col = next((c for c in df.columns if c.lower() in col_hint or col_hint in c.lower()), None)
                if target_col and pd.api.types.is_numeric_dtype(df[target_col]):
                    df = df.sort_values(by=target_col, ascending=ascending).head(1)
                    conditions.append(f"{target_col} is {kind}")
                    sorted_col = target_col
                    break

        id_col = next((c for c in df.columns if
                       any(x in c.lower() for x in ["id", "key", "name", "code", "index", "country", "region"])),
                      df.columns[0])

        if len(df) == len(self.full_data): return None, ""

        meta_info = ""
        if sorted_col:
            meta_info = f" | SortCol: {sorted_col}"
        elif target_val_col:
            meta_info = f" | TargetCol: {target_val_col}"

        return df, f"Conditions: {' AND '.join(conditions)} | ID: {id_col}{meta_info}"

    def generate_response(self, query: str):
        """Unified RAG + SQL + NLP Engine."""
        q_lower = query.lower()

        # 1. Section Extraction Task
        section_match = re.search(
            r"(extract|give|show|only)\s+the\s+(introduction|conclusion|abstract|methods|results|discussion)", q_lower)
        if section_match:
            section_name = section_match.group(2)
            extracted_content = self._extract_section(section_name)
            if extracted_content:
                return f"**Extracted Section: {section_name.capitalize()}**\n\n{extracted_content}", []
            return f"Could not precisely locate the '{section_name}' section.", []

        # 2. Word Count Task
        if any(word in q_lower for word in ["word count", "how many words", "count words"]):
            total_words = sum([len(word_tokenize(t)) for t in self.corpus])
            return f"**Word Count Analysis**\n\nTotal words in knowledge base: **{total_words:,}**", []

        # 3. Summarization Task
        if any(word in q_lower for word in ["summarize", "summary", "brief", "content"]):
            context = self.retrieve(query, top_k=10)
            if not context: return "No relevant content found to summarize.", []
            summary = self._generate_nlp_summary([c['text'] for c in context])
            return f"**Contextual Summary**\n\n{summary}", context

        # 4. Structured Data Query (Targeted Filters and List Retrieval)
        if self.full_data is not None:
            filtered_df, filter_msg = self._execute_sql_logic(query)
            if filtered_df is not None:
                parts = filter_msg.split(" | ")
                clean_cond = parts[0]
                meta = parts[1] if len(parts) > 1 else ""
                id_col = next((c for c in filtered_df.columns if any(
                    x in c.lower() for x in ["id", "key", "name", "code", "index", "country", "region"])),
                              filtered_df.columns[0])

                # Full Record Extraction check
                if any(x in q_lower for x in
                       ["entire row", "full details", "all info", "everything about", "record of", "details of"]):
                    if not filtered_df.empty:
                        results = []
                        for i in range(min(len(filtered_df), 3)):
                            row_data = filtered_df.iloc[i].to_dict()
                            formatted_row = "\n".join([f"- **{k}**: {v}" for k, v in row_data.items()])
                            results.append(f"### Entry {i + 1} Details:\n{formatted_row}")
                        return f"**Full Record Extraction**\n{clean_cond}\n\n" + "\n\n".join(results), []

                # Targeted Value vs List results
                if "TargetCol:" in filter_msg and not filtered_df.empty:
                    t_col = filter_msg.split("TargetCol: ")[1].strip()
                    val = filtered_df.iloc[0][t_col]
                    identity = filtered_df.iloc[0][id_col]
                    ans = f"The **{t_col}** for **{identity}** is **{val:,}**."
                elif "SortCol:" in filter_msg and len(filtered_df) == 1:
                    s_col = filter_msg.split("SortCol: ")[1].strip()
                    val = filtered_df.iloc[0][s_col]
                    identity = filtered_df.iloc[0][id_col]
                    kind = "highest" if any(x in clean_cond.lower() for x in ["highest", "max", "top"]) else "lowest"
                    ans = f"The record with the **{kind} {s_col}** is **{identity}** with a value of **{val:,}**."
                else:
                    count = len(filtered_df)
                    ids = filtered_df[id_col].astype(str).tolist()
                    if count == 0:
                        ans = "No matching records found for the specified criteria."
                    else:
                        ans = f"Found **{count}** matching entries based on your criteria.\n\n**List of {id_col}s:**\n" + ", ".join(
                            ids[:100])
                        if count > 100: ans += f" ... (and {count - 100} more)"

                return f"**Data Query Result**\n{clean_cond}\n\n{ans}", []

        # 5. Fallback Semantic RAG
        context = self.retrieve(query)
        return "The information has been retrieved from the synchronized knowledge base.", context

    def _generate_nlp_summary(self, text_list: list):
        full_text = " ".join(text_list)
        sentences = sent_tokenize(full_text)
        if len(sentences) <= 3: return full_text
        words = word_tokenize(full_text.lower())
        freq_table = {}
        for word in words:
            if word not in self.stop_words and word.isalnum():
                freq_table[word] = freq_table.get(word, 0) + 1
        sentence_scores = {s: sum(freq_table.get(w, 0) for w in word_tokenize(s.lower())) for s in sentences}
        return " ".join(sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:4])

    def _extract_section(self, section_name: str):
        section_name = section_name.lower()
        candidates = [t for t in self.corpus if re.search(rf"(?m)^(\d+\.?)?\s*{section_name}", t)]
        if not candidates:
            res = self.retrieve(section_name, top_k=5)
            return "\n\n".join([r['text'] for r in res])
        return "\n\n".join(candidates)