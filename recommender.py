import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ast

# --- Load MovieLens (old movies, has ratings) ---
ratings = pd.read_csv('ml-100k/u.data', sep='\t',
                      names=['user_id', 'movie_id', 'rating', 'timestamp'])

ml_movies = pd.read_csv('ml-100k/u.item', sep='|', encoding='latin-1',
                     names=['movie_id', 'title', 'release_date', 'video_date',
                            'imdb_url', 'unknown', 'action', 'adventure',
                            'animation', 'children', 'comedy', 'crime',
                            'documentary', 'drama', 'fantasy', 'noir',
                            'horror', 'musical', 'mystery', 'romance',
                            'sci_fi', 'thriller', 'war', 'western'])

genre_cols = ['action','adventure','animation','children','comedy','crime',
              'documentary','drama','fantasy','noir','horror','musical',
              'mystery','romance','sci_fi','thriller','war','western']

ml_movies['genres'] = ml_movies[genre_cols].apply(
    lambda row: ' '.join([g for g, v in zip(genre_cols, row) if v == 1]), axis=1
)

movie_stats = ratings.groupby('movie_id')['rating'].agg(['mean','count']).reset_index()
movie_stats.columns = ['movie_id', 'avg_rating', 'rating_count']
ml_movies = ml_movies.merge(movie_stats, on='movie_id', how='left').fillna(0)

ml_movies_clean = ml_movies[['title', 'genres', 'avg_rating', 'rating_count']].copy()
ml_movies_clean['source'] = 'classic'
ml_movies_clean['year'] = ml_movies['release_date'].str.extract(r'(\d{4})').fillna('').astype(str)


# --- Load TMDb (recent movies) ---
tmdb = pd.read_csv('tmdb_5000_movies.csv')

def parse_genres(x):
    try:
        return ' '.join([g['name'].lower().replace(' ', '_')
                         for g in ast.literal_eval(x)])
    except:
        return ''

tmdb['genres'] = tmdb['genres'].apply(parse_genres)
tmdb['avg_rating'] = (tmdb['vote_average'] / 2).round(1)  # scale 10 -> 5
tmdb['rating_count'] = tmdb['vote_count']
tmdb['source'] = 'modern'
tmdb['year'] = pd.to_datetime(tmdb['release_date'], errors='coerce').dt.year.astype(str)

tmdb_clean = tmdb[['title', 'genres', 'avg_rating', 'rating_count', 'source', 'year']].copy()


# --- Combine both datasets ---
movies = pd.concat([ml_movies_clean, tmdb_clean], ignore_index=True)
movies = movies.drop_duplicates(subset='title').reset_index(drop=True)


# --- Build content-based model on combined data ---
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(movies['genres'].fillna(''))
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


def get_content_recommendations(title, n=10, min_ratings=50):
    idx = movies[movies['title'].str.contains(title, case=False)].index
    if len(idx) == 0:
        return None
    idx = idx[0]
    sim_scores = sorted(enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:]
    results = []
    for i, score in sim_scores:
        row = movies.iloc[i]
        if row['rating_count'] >= min_ratings:
            results.append({
                'title': row['title'],
                'genres': row['genres'],
                'avg_rating': round(float(row['avg_rating']), 1),
                'rating_count': int(row['rating_count']),
                'source': row['source'],
                'year': row['year']
            })
        if len(results) == n:
            break
    return results


def get_trending(n=20, source='all'):
    filtered = movies.copy()
    if source == 'classic':
        filtered = filtered[filtered['source'] == 'classic']
    elif source == 'modern':
        filtered = filtered[filtered['source'] == 'modern']
    filtered = filtered[filtered['rating_count'] >= 50]
    filtered = filtered.sort_values('rating_count', ascending=False).head(n)
    return [{'title': r['title'], 'genres': r['genres'],
             'avg_rating': round(float(r['avg_rating']), 1),
             'rating_count': int(r['rating_count']),
             'source': r['source'], 'year': r['year']}
            for _, r in filtered.iterrows()]