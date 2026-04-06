import streamlit as st

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

@st.cache_data
def load_model():
    from recommender import movies, get_content_recommendations, get_trending
    return movies, get_content_recommendations, get_trending

@st.cache_data
def get_closest_matches(title, n=5):
    matches = movies[movies['title'].str.contains(title, case=False)]['title'].head(n).tolist()
    return matches

@st.cache_data
def get_by_genre(genres, source='all', min_r=50, n=20):
    filtered = movies.copy()
    if source != 'all':
        filtered = filtered[filtered['source'] == source]
    filtered = filtered[filtered['rating_count'] >= min_r]
    filtered = filtered[filtered['genres'].apply(
        lambda g: any(genre in g for genre in genres)
    )]
    filtered = filtered.sort_values('avg_rating', ascending=False).head(n)
    return [{'title': r['title'], 'genres': r['genres'],
             'avg_rating': round(float(r['avg_rating']), 1),
             'rating_count': int(r['rating_count']),
             'source': r['source'], 'year': str(r['year'])}
            for _, r in filtered.iterrows()]

movies, get_content_recs, get_trending = load_model()

def stars(rating):
    full = int(round(rating))
    return "★" * full + "☆" * (5 - full)

def show_results(results):
    for i, r in enumerate(results, 1):
        col_info, col_meta = st.columns([3, 1])
        with col_info:
            st.markdown(f"**{i}. {r['title']}** ({r['year']})")
            st.caption(r['genres'].replace('_', ' '))
        with col_meta:
            st.markdown(f"{stars(r['avg_rating'])} {r['avg_rating']}")
            st.caption(f"{r['rating_count']} ratings")
            badge = "🎬 Modern" if r['source'] == 'modern' else "🏛️ Classic"
            st.caption(badge)
        st.divider()

st.title("🎬 Movie Recommender")
st.write("Content-Based Filtering · Classic + Modern movies")

tab1, tab2, tab3 = st.tabs(["By Movie", "Trending", "By Genre"])

with tab1:
    st.subheader("Find similar movies")
    movie_name = st.text_input("Enter a movie title", "Toy Story")

    col1, col2 = st.columns(2)
    with col1:
        min_r = st.slider("Minimum ratings", 10, 500, 50)
    with col2:
        n = st.slider("Results to show", 5, 20, 10)

    if st.button("Recommend", use_container_width=True):
        with st.spinner("Finding similar movies..."):
            recs = get_content_recs(movie_name, n * 3, min_r)

        if recs is None:
            st.error("Movie not found!")
            closest = get_closest_matches(movie_name)
            if closest:
                st.write("Did you mean one of these?")
                for match in closest:
                    st.button(match, key=f"suggest_{match}")
        elif len(recs) == 0:
            st.warning("No results. Try lowering the minimum ratings.")
        else:
            show_results(recs[:n])

with tab2:
    st.subheader("Popular movies")
    source_filter = st.radio("Show", ["all", "modern", "classic"],
                              horizontal=True,
                              format_func=lambda x: x.title())
    with st.spinner("Loading..."):
        trending = get_trending(20, source=source_filter)
    show_results(trending)

with tab3:
    st.subheader("Browse by genre")

    all_genres = ['action', 'adventure', 'animation', 'comedy', 'crime',
                  'documentary', 'drama', 'fantasy', 'horror', 'mystery',
                  'romance', 'sci_fi', 'thriller', 'war', 'western']

    selected_genres = st.multiselect(
        "Pick one or more genres",
        all_genres,
        default=['action'],
        format_func=lambda x: x.replace('_', ' ').title()
    )

    col1, col2 = st.columns(2)
    with col1:
        source_g = st.radio("Source", ["all", "modern", "classic"],
                             horizontal=True,
                             format_func=lambda x: x.title(),
                             key="genre_source")
    with col2:
        min_r_g = st.slider("Minimum ratings", 10, 500, 50, key="genre_min")

    n_g = st.slider("Results to show", 5, 30, 15, key="genre_n")

    if st.button("Browse", use_container_width=True):
        if not selected_genres:
            st.warning("Please select at least one genre.")
        else:
            with st.spinner("Loading..."):
                results = get_by_genre(selected_genres, source_g, min_r_g, n_g)
            if len(results) == 0:
                st.warning("No movies found. Try different filters.")
            else:
                st.success(f"Found {len(results)} movies")
                show_results(results)