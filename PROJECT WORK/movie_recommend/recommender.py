"""
Movie Recommendation System
============================
Implements two techniques:
  1. Content-Based Filtering  -> recommends movies similar to a given movie
                                 (based on genre similarity, TF-IDF + cosine similarity)
  2. Collaborative Filtering  -> recommends movies based on ratings from
                                 similar users (user-based, cosine similarity)

Author: (your name)
Usage:
    python recommender.py
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
def load_data(movies_path="data/movies.csv", ratings_path="data/ratings.csv"):
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    return movies, ratings


# ---------------------------------------------------------------------------
# 2. CONTENT-BASED FILTERING  (genre similarity)
# ---------------------------------------------------------------------------
class ContentBasedRecommender:
    """Recommends movies similar to a given movie, using genre text."""

    def __init__(self, movies: pd.DataFrame):
        self.movies = movies.reset_index(drop=True)
        # Turn "Action|Sci-Fi|Thriller" into "Action Sci-Fi Thriller"
        genre_text = self.movies["genres"].str.replace("|", " ", regex=False)

        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(genre_text)
        self.similarity = cosine_similarity(self.tfidf_matrix)

        self.title_to_index = pd.Series(
            self.movies.index, index=self.movies["title"].str.lower()
        )

    def recommend(self, title: str, top_n: int = 5):
        title_key = title.lower()
        if title_key not in self.title_to_index:
            close = self.movies[self.movies["title"].str.lower().str.contains(title_key)]
            if close.empty:
                return f"Movie '{title}' not found in dataset."
            idx = close.index[0]
        else:
            idx = self.title_to_index[title_key]

        scores = list(enumerate(self.similarity[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]  # exclude itself

        result = self.movies.iloc[[i for i, _ in scores]][["title", "genres"]].copy()
        result["similarity_score"] = [round(s, 3) for _, s in scores]
        return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. COLLABORATIVE FILTERING  (user-based, ratings similarity)
# ---------------------------------------------------------------------------
class CollaborativeRecommender:
    """Recommends movies based on ratings patterns of similar users."""

    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        self.movies = movies
        self.ratings = ratings

        # Build user-item matrix: rows = users, columns = movies, values = ratings
        self.user_item_matrix = ratings.pivot_table(
            index="userId", columns="movieId", values="rating"
        )

        # Fill NaN with 0 for similarity computation, compute user-user similarity
        filled = self.user_item_matrix.fillna(0)
        self.user_similarity = pd.DataFrame(
            cosine_similarity(filled),
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index,
        )

    def recommend(self, user_id: int, top_n: int = 5, n_similar_users: int = 3):
        if user_id not in self.user_item_matrix.index:
            return f"User {user_id} not found in dataset."

        # Find most similar users (excluding self)
        similar_users = (
            self.user_similarity[user_id]
            .drop(index=user_id)
            .sort_values(ascending=False)
            .head(n_similar_users)
        )

        # Movies the target user has already rated
        already_rated = set(
            self.user_item_matrix.loc[user_id].dropna().index
        )

        # Weighted average rating from similar users for unseen movies
        scores = {}
        for other_user, sim_score in similar_users.items():
            if sim_score <= 0:
                continue
            other_ratings = self.user_item_matrix.loc[other_user].dropna()
            for movie_id, rating in other_ratings.items():
                if movie_id in already_rated:
                    continue
                scores.setdefault(movie_id, []).append(rating * sim_score)

        if not scores:
            return "Not enough data to generate recommendations for this user."

        avg_scores = {m: sum(v) / len(v) for m, v in scores.items()}
        ranked = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

        movie_ids = [m for m, _ in ranked]
        result = self.movies[self.movies["movieId"].isin(movie_ids)][
            ["movieId", "title", "genres"]
        ].copy()
        score_map = dict(ranked)
        result["predicted_score"] = result["movieId"].map(score_map).round(2)
        return result.sort_values("predicted_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. DEMO / ENTRY POINT
# ---------------------------------------------------------------------------
def main():
    movies, ratings = load_data()

    print("=" * 60)
    print("CONTENT-BASED FILTERING")
    print("=" * 60)
    cb = ContentBasedRecommender(movies)
    movie_choice = "The Matrix"
    print(f"\nBecause you liked: {movie_choice}\n")
    print(cb.recommend(movie_choice, top_n=5))

    print("\n" + "=" * 60)
    print("COLLABORATIVE FILTERING")
    print("=" * 60)
    cf = CollaborativeRecommender(ratings, movies)
    user_choice = 1
    print(f"\nRecommended for User {user_choice} (based on similar users):\n")
    print(cf.recommend(user_choice, top_n=5))


if __name__ == "__main__":
    main()
