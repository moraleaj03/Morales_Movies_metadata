# Mini-Project 2 (2026-05-07)

This project implements a Flask-based Retrieval Augmented Generation (RAG) app for movie metadata.

## Requirements Mapping

- Load data from CSV URL using pandas: implemented in `load_and_prepare_data()`
- Keep useful columns (`title`, `overview`, `genres`, `release_date`, `vote_average`): filtered via `DISPLAY_COLUMNS`
- Build retrieval index with TF-IDF and cosine similarity: `TfidfVectorizer` + `cosine_similarity`
- Retrieve top 5 rows per question: `TOP_K = 5` in `retrieve_rows()`
- Build context block from retrieved rows: `build_context()`
- Call Ollama API endpoint with `minimax-m2.1:cloud`: `ask_ollama()`
- Show retrieved rows and final answer in UI: rendered in `templates/index.html`
- Handle empty input and API errors gracefully: handled in Flask route and try/except blocks
