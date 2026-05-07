from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests
from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

CSV_URL = "https://hiperc.buffalostate.edu/courses/movies_metadata.csv"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "minimax-m2.1:cloud"
DISPLAY_COLUMNS = ["title", "overview", "genres", "release_date", "vote_average"]
TOP_K = 5


@dataclass
class RetrievalStore:
    df: pd.DataFrame
    vectorizer: TfidfVectorizer
    matrix: Any


def load_movies() -> RetrievalStore:
    try:
        df = pd.read_csv(CSV_URL)
    except Exception as exc:
        # Some local Python/OpenSSL setups fail HTTPS cert verification with pandas URL loading.
        if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
            raise
        response = requests.get(CSV_URL, timeout=60, verify=False)
        response.raise_for_status()
        df = pd.read_csv(io.StringIO(response.text))
    available_columns = [col for col in DISPLAY_COLUMNS if col in df.columns]
    if "overview" not in available_columns:
        raise ValueError("Expected an 'overview' column in the CSV data.")

    cleaned = df[available_columns].copy()
    cleaned = cleaned.dropna(subset=["overview"])
    cleaned["overview"] = cleaned["overview"].astype(str)
    cleaned = cleaned.fillna("")

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(cleaned["overview"])
    return RetrievalStore(df=cleaned.reset_index(drop=True), vectorizer=vectorizer, matrix=matrix)


def retrieve_movies(question: str, top_k: int = TOP_K) -> pd.DataFrame:
    if STORE is None:
        raise ValueError(LOAD_ERROR or "Movie data is unavailable.")
    query_vec = STORE.vectorizer.transform([question])
    scores = cosine_similarity(query_vec, STORE.matrix)[0]
    top_indices = scores.argsort()[::-1][:top_k]
    rows = STORE.df.iloc[top_indices].copy()
    rows["similarity_score"] = scores[top_indices]
    return rows


def build_context(rows: pd.DataFrame) -> str:
    parts: list[str] = []
    for idx, row in enumerate(rows.to_dict(orient="records"), start=1):
        parts.append(
            (
                f"Movie {idx} (score: {float(row.get('similarity_score', 0.0)):.4f})\n"
                f"Title: {row.get('title', '')}\n"
                f"Overview: {row.get('overview', '')}\n"
                f"Genres: {row.get('genres', '')}\n"
                f"Release Date: {row.get('release_date', '')}\n"
                f"Vote Average: {row.get('vote_average', '')}"
            )
        )
    return "\n\n".join(parts)


def ask_ollama(question: str, context: str) -> str:
    prompt = (
        "You are a movie assistant. Use only the retrieved movie context to answer.\n"
        "If the context does not contain enough detail, say so clearly.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        "Answer:"
    )

    payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
    response = requests.post(OLLAMA_URL, json=payload, timeout=60)
    response.raise_for_status()
    data = response.json()
    answer = data.get("response", "").strip()
    if not answer:
        raise ValueError("LLM returned an empty response.")
    return answer


def initialize_store() -> RetrievalStore:
    return load_movies()


try:
    STORE = initialize_store()
    LOAD_ERROR = ""
except Exception as exc:  # pragma: no cover
    STORE = None
    LOAD_ERROR = f"Failed to initialize movie data: {exc}"


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    user_question = ""
    answer = ""
    error = LOAD_ERROR
    retrieved_rows: list[dict[str, Any]] = []

    if request.method == "POST":
        user_question = request.form.get("question", "").strip()

        if not user_question:
            error = "Please enter a question before submitting."
        elif STORE is None:
            error = LOAD_ERROR or "Movie data is unavailable."
        else:
            try:
                top_rows = retrieve_movies(user_question, top_k=TOP_K)
                retrieved_rows = top_rows.to_dict(orient="records")
                context = build_context(top_rows)
                answer = ask_ollama(user_question, context)
            except requests.RequestException as exc:
                error = f"Ollama request failed: {exc}"
            except Exception as exc:
                error = f"Unable to generate answer: {exc}"

    return render_template(
        "index.html",
        question=user_question,
        answer=answer,
        error=error,
        retrieved_rows=retrieved_rows,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5005)
