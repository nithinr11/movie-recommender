# 🎬 Movie Recommender System

A content-based movie recommender system built with Python and Streamlit that suggests movies based on genre similarity using both classic and modern movie datasets.

## Live Demo
[Coming soon — deploying on Streamlit Cloud]

## Features
- Find similar movies based on content-based filtering
- Browse trending movies filtered by classic or modern era
- Browse movies by genre with custom filters
- Combined dataset of 6000+ movies (MovieLens + TMDb)
- Minimum ratings filter to avoid obscure recommendations
- "Did you mean?" suggestions for unrecognized titles

## How It Works
The recommender uses **TF-IDF vectorization** on movie genres combined with **cosine similarity** to find movies that are most similar to a given input. The higher the cosine similarity score, the more alike two movies are in terms of genre profile.

## Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas | Data processing |
| Scikit-learn | TF-IDF + cosine similarity |
| Streamlit | Web interface |
| NumPy | Matrix operations |

## Project Structure
movie-recommender/
├── app.py              # Streamlit UI
├── recommender.py      # ML logic
├── requirements.txt    # Dependencies
├── ml-100k/            # MovieLens dataset (download separately)
└── tmdb_5000_movies.csv # TMDb dataset (download separately)

## Setup Instructions

### 1. Clone the repository
git clone https://github.com/nithinr11/movie-recommender.git
cd movie-recommender

### 2. Install dependencies
pip install -r requirements.txt

### 3. Download datasets
- **MovieLens 100K** — https://grouplens.org/datasets/movielens/100k/  
  Extract and place the `ml-100k` folder in the project root

- **TMDb 5000 Movies** — https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata  
  Download `tmdb_5000_movies.csv` and place it in the project root

### 4. Run the app
streamlit run app.py

## Screenshots
*(Add screenshots here)*

## Dataset Credits
- [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens Research
- [TMDb 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) via Kaggle

## Author
**Nithin** — [github.com/nithinr11](https://github.com/nithinr11)
