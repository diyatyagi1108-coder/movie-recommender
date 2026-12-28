import pickle
from pathlib import Path
import streamlit as st
import pandas as pd
import gzip


st.set_page_config(page_title="Movie Recommender")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "movies_metadata.csv"

if not (PROJECT_DIR / "movie_list.pkl").exists():
    PROJECT_DIR = BASE_DIR


# Load files
with gzip.open(PROJECT_DIR / "movie_list.pkl.gz", "rb") as file:
    movies = pickle.load(file)

with gzip.open(PROJECT_DIR / "recommendation_model.pkl.gz", "rb") as file:
    model = pickle.load(file)

word_counts = model["word_counts"]
magnitudes = model["magnitudes"]
word_index = model["word_index"]


# Poster files load karo
poster_csv = PROJECT_DIR / "MovieGenre.csv"
poster_folder = PROJECT_DIR / "posters"

if not poster_folder.exists():
    poster_folder = PROJECT_DIR / "SampleMoviePosters"

poster_data = pd.read_csv(poster_csv, encoding="latin1")

# Poster files ka list
poster_files = {
    file.stem.lower(): file
    for file in poster_folder.rglob("*")
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
}


def get_poster(movie_title):
    rows = poster_data[
        poster_data["Title"].astype(str).str.lower()
        == movie_title.lower()
    ]

    if rows.empty:
        return None

    imdb_id = str(rows.iloc[0]["imdbId"]).strip().lower()

    possible_names = [
        imdb_id,
        imdb_id.replace("tt", ""),
        "tt" + imdb_id.replace("tt", "")
    ]

    for name in possible_names:
        if name in poster_files:
            return poster_files[name]

    return None


def recommend(movie_index):
    selected_words = word_counts[movie_index]
    possible_movies = set()

    for word in selected_words:
        if word in word_index:
            possible_movies.update(word_index[word])

    scores = []

    for other_index in possible_movies:

        if other_index == movie_index:
            continue

        dot_product = 0

        for word, count in selected_words.items():
            dot_product += count * word_counts[other_index].get(word, 0)

        denominator = (
            magnitudes[movie_index] *
            magnitudes[other_index]
        )

        if denominator != 0:
            score = dot_product / denominator
            scores.append((other_index, score))

    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[:5]


# App
st.title("Movie Recommendation System")

titles = movies["title"].dropna().astype(str).tolist()

selected_movie = st.selectbox(
    "Select a movie",
    titles
)

if st.button("Show Recommendations"):

    movie_index = titles.index(selected_movie)
    recommendations = recommend(movie_index)

    st.subheader("Recommended Movies")

    columns = st.columns(5)

    for column, (index, score) in zip(columns, recommendations):

        movie_title = movies.iloc[index]["title"]
        poster = get_poster(movie_title)

        with column:
            st.write(movie_title)

            if poster:
                st.image(str(poster), use_container_width=True)
            else:
                st.write("Poster not found")
