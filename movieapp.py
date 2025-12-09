import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import MinMaxScaler

# ------------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------------
st.set_page_config(
    page_title="Movie Recommendation System",
    layout="wide"
)

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
@st.cache_data
def load_data():
    movies = pd.read_csv(r"C:\Users\HANIYA\Downloads\MOVIELENS_CLEANED\movies.csv")
    ratings = pd.read_csv(r"C:\Users\HANIYA\Downloads\MOVIELENS_CLEANED\ratings.csv")
    return movies, ratings

movies, ratings = load_data()

# ------------------------------------------------------------
# CONTENT-BASED FILTERING (TF-IDF)
# ------------------------------------------------------------
@st.cache_resource
def build_content_model():
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(movies["genres"].fillna(""))
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()
    return cosine_sim, indices

cosine_sim, indices = build_content_model()

def recommend_content(title, n=10):
    if title not in indices:
        return ["Movie not found."]
    idx = indices[title]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in scores]
    return movies["title"].iloc[movie_indices].tolist()

# ------------------------------------------------------------
# HYBRID MODEL (Content + Popularity)
# ------------------------------------------------------------
item_mean = ratings.groupby("movieId")["rating"].mean()
scaler = MinMaxScaler()
pop_scaled = scaler.fit_transform(item_mean.values.reshape(-1,1)).flatten()
popularity_norm = pd.Series(pop_scaled, index=item_mean.index)

title_to_id = movies.set_index("title")["movieId"].to_dict()

def hybrid_recommend(title, w_content=0.6, w_pop=0.4, n=10):
    try:
        content_list = recommend_content(title, n=len(movies))
    except:
        return ["Movie not found"]

    total = len(content_list)
    combined = {}

    for rank, t in enumerate(content_list):
        mid = title_to_id.get(t)
        if mid is None:
            continue
        content_score = 1 - (rank / total)
        pop_score = popularity_norm.get(mid, 0)
        combined_score = w_content * content_score + w_pop * pop_score
        combined[t] = combined_score

    return pd.Series(combined).sort_values(ascending=False).head(n).index.tolist()

# ------------------------------------------------------------
# UI LAYOUT
# ------------------------------------------------------------
st.title("🎬 Movie Recommendation System")
st.write("A simple, fast and professional recommendation system using MovieLens 100K dataset.")

menu = st.sidebar.radio(
    "Navigation",
    ["Home", "Content-Based", "Hybrid", "Popular Movies"]
)

# ------------------------------------------------------------
# HOME PAGE
# ------------------------------------------------------------
if menu == "Home":
    st.header("Welcome!")
    st.write("""
    This dashboard includes:
    - ⭐ **Content-Based Recommendations**
    - ⭐ **Hybrid Recommendations** (Content + Popularity)
    - ⭐ **Popular Movies Section**
    
    
    """)

# ------------------------------------------------------------
# CONTENT-BASED PAGE
# ------------------------------------------------------------
elif menu == "Content-Based":
    st.header("🎭 Content-Based Movie Recommendations")

    movie = st.selectbox("Choose a movie", sorted(movies["title"].tolist()))

    if st.button("Recommend"):
        recs = recommend_content(movie)
        st.subheader("Top Recommendations")
        for r in recs:
            st.write("•", r)

# ------------------------------------------------------------
# HYBRID PAGE
# ------------------------------------------------------------
elif menu == "Hybrid":
    st.header("⚡ Hybrid Recommendations (Content + Popularity)")

    movie = st.selectbox("Choose a movie", sorted(movies["title"].tolist()))

    w_content = st.slider("Content Weight", 0.0, 1.0, 0.6)
    w_pop = 1 - w_content

    if st.button("Recommend"):
        recs = hybrid_recommend(movie, w_content, w_pop)
        st.subheader("Top Hybrid Recommendations")
        for r in recs:
            st.write("•", r)

# ------------------------------------------------------------
# POPULAR MOVIES PAGE
# ------------------------------------------------------------
elif menu == "Popular Movies":
    st.header("🌟 Top Movies by Popularity (Average Rating)")

    top = item_mean.sort_values(ascending=False).head(20)
    titles = [movies[movies["movieId"] == mid]["title"].values[0] for mid in top.index]

    for t in titles:
        st.write("•", t)
