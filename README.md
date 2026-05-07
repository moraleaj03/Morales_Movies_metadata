# Morales_Movie_metadata

Flask mini-project demonstrating Retrieval Augmented Generation (RAG) over movie metadata using TF-IDF retrieval and Ollama-hosted LLM inference.

## Features

- Loads movie data from a CSV URL with `pandas`
- Keeps key metadata fields: `title`, `overview`, `genres`, `release_date`, `vote_average`
- Builds a TF-IDF index over movie overviews
- Retrieves top 5 relevant rows for each user question using cosine similarity
- Builds a context block from retrieved rows
- Calls Ollama API at `http://localhost:11434/api/generate` with model `minimax-m2.1:cloud`
- Displays both retrieved rows and final answer in the web UI
- Handles empty input and API/LLM errors gracefully

## Project Structure

- `app.py` - Flask app and retrieval/LLM logic
- `templates/index.html` - Web interface
- `requirements.txt` - Python dependencies
- `mini-project2.md` - Assignment submission notes

## Setup

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure Ollama is running locally and has access to model `minimax-m2.1:cloud`.
4. Run the app:

```bash
python app.py
```

5. Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## Notes

- Default CSV URL is set in `app.py` as:
  - `https://raw.githubusercontent.com/erikgregorywebb/movies-dataset/master/tmdb_5000_movies.csv`
- You can override the dataset URL with an environment variable:

```bash
export MOVIE_CSV_URL="YOUR_CSV_URL"
```
