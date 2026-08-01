# 🎬 Movie Recommendation System

A content-based movie recommendation system built using **TF-IDF vectorization** and **Cosine Similarity**. Given a movie name, it returns the top 5 most similar movies based on their content (keywords, cast, crew, and overview).

---

## 🗂️ Project Structure

```
Movie_Recommendation_System_ML/
├── src/
│   ├── data_ingestion.py       # Fetches and merges raw datasets
│   ├── data_preprocessing.py   # Text cleaning and feature engineering
│   ├── model.py                # TF-IDF vectorization and artifact saving
│   └── recomenned.py           # Cosine similarity based recommendation
├── data/
│   ├── raw/
│   │   └── raw_df.csv          # Merged raw dataset
│   └── processed/
│       └── processed.csv       # Cleaned and processed dataset
├── artifacts/
│   ├── vectorizor.joblib       # Fitted TF-IDF vectorizer
│   └── vectors.joblib          # Document vectors matrix
├── logs/                       # Per-stage log files
├── experiments/
│   └── Movie.ipynb             # Exploratory notebook
├── dvc.yaml                    # DVC pipeline definition
├── dvc.lock                    # DVC pipeline state (auto-generated)
└── requirements.txt
```

---

## ⚙️ Pipeline Stages (DVC)

The project uses **DVC** to manage a reproducible 4-stage ML pipeline.

```
data_ingestion → data_preprocessing → model → recommend
```

### Stage 1 — Data Ingestion (`src/data_ingestion.py`)
- Loads `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`
- Selects relevant columns: `id`, `keywords`, `overview`
- Merges both datasets on `movie_id`
- Drops null and duplicate rows
- Saves merged output to `data/raw/raw_df.csv`

### Stage 2 — Data Preprocessing (`src/data_preprocessing.py`)
- Parses JSON columns: `keywords`, `cast`, `crew`
- Extracts top 3 cast members and director name
- Removes spaces from names to treat them as single tokens (e.g. `SamWorthington`)
- Combines keywords + cast + crew into a `summary` column
- Merges `summary` into `overview` to form the final tags
- Applies full text preprocessing pipeline:
  - Lowercase conversion
  - Punctuation removal
  - Stop word removal (NLTK)
  - Stemming (Porter Stemmer)
- Saves cleaned data to `data/processed/processed.csv`

### Stage 3 — Model / Feature Engineering (`src/model.py`)
- Loads `processed.csv`
- Applies **TF-IDF Vectorization** with `max_features=5000`
- Saves the fitted vectorizer and vectors matrix to `artifacts/` using `joblib`

### Stage 4 — Recommend (`src/recomenned.py`)
- Loads processed data and saved artifacts
- Computes **Cosine Similarity** between the input movie and all others
- Returns the **top 5 most similar movies**

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
pip install pandas scikit-learn nltk joblib scipy
```

### 2. Run the full pipeline
```bash
python -m dvc repro
```

### 3. Force re-run all stages
```bash
python -m dvc repro --force
```

### 4. Run as a tracked experiment
```bash
dvc exp run
```

---

## 🔁 Experiment Tracking with DVC

| Command | Description |
|---|---|
| `dvc exp run` | Run pipeline and auto-save as experiment |
| `dvc exp show` | View all experiments in a table |
| `dvc exp apply exp-<id>` | Restore data/artifacts of a specific experiment |
| `dvc exp branch exp-<id> <name>` | Create a git branch from an experiment |
| `dvc checkout` | Sync data to match current `dvc.lock` |
| `dvc install` | Auto-run `dvc checkout` on every `git checkout` |

---

## 🧠 How Recommendation Works

1. Each movie's `overview` + `keywords` + `cast` + `crew` is combined into a single text blob
2. Text is cleaned and stemmed
3. TF-IDF converts each movie into a vector of 5000 features
4. When you query a movie, cosine similarity is computed between that movie's vector and all others
5. Top 5 highest similarity scores (excluding itself) are returned

```python
# Example
recommend_movie("Spider-Man 3", vectorizer, vector, df)

# Output:
# Spider-Man
# Spider-Man 2
# The Amazing Spider-Man
# Fantastic Four
# X-Men
```

---

## 📊 Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `scikit-learn` | TF-IDF vectorization, cosine similarity |
| `nltk` | Stopword removal, tokenization, stemming |
| `joblib` | Saving/loading model artifacts |
| `DVC` | Pipeline reproducibility and experiment tracking |
| `logging` | Per-stage structured logging |

---

## 📝 Logs

Each pipeline stage writes logs to the `logs/` directory:
- `logs/data_ingestion.log`
- `logs/data_preprocessing.log`
- `logs/model.log`
- `logs/recommend.log`
