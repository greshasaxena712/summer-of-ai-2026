
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack


# 1. Load dataset
BASE_DIR = Path(__file__).parent
df = pd.read_csv(BASE_DIR / "movies copy.csv")


# 2. Preprocess data
df["title"] = df["title"].str.lower()

df["genres_clean"] = df["genres"].str.replace(
    "|", " ", regex=False
).str.strip()

df["combined_features"] = (
    df["title"] + " " + df["genres_clean"]
)


# 3. Separate TF-IDF Vectorization

# Vectorize movie titles
title_vectorizer = TfidfVectorizer()
title_matrix = title_vectorizer.fit_transform(df["title"])

# Vectorize genres
genre_vectorizer = TfidfVectorizer()
genre_matrix = genre_vectorizer.fit_transform(df["genres_clean"])

# Give genres more importance
genre_weight = 2

# Combine both feature matrices
tfidf_matrix = hstack([
    title_matrix,
    genre_weight * genre_matrix
]).tocsr()


# 4. Recommendation function
def recommend_movies(movie_name, n=5):

    search_name = movie_name.lower().strip()

    # Normalize spaces
    search_name = " ".join(search_name.split())

    # Exact match first
    matches = df[df["title"] == search_name]

    # If exact match doesn't exist, try partial match
    if matches.empty:
        matches = df[df["title"].str.contains(
            search_name, case=False, na=False
        )]

    if matches.empty:
        print("Movie not found!")
        return

    if len(matches) > 1:
        print("\nMultiple movies found:")
        for title in matches["title"].head(10):
            print("-", title)
        print("\nPlease enter a more specific title.")
        return

    movie_idx = matches.index[0]
    movie_title = df.iloc[movie_idx]["title"]

    similarity_scores = cosine_similarity(
        tfidf_matrix[movie_idx],
        tfidf_matrix
    ).flatten()

    similar_movies = similarity_scores.argsort()[::-1]

    print(f"\nMovies similar to: {movie_title}\n")

    count = 0

    for idx in similar_movies:

        if idx == movie_idx:
            continue

        print(df.iloc[idx]["title"])
        print("Genres:", df.iloc[idx]["genres"])
        print("Similarity Score:", round(similarity_scores[idx], 3))
        print()

        count += 1

        if count == n:
            break


# 5. User input
movie_name = input("Enter a movie name: ").strip()
recommend_movies(movie_name)
