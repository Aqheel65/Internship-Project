# Movie Recommendation System

A simple movie recommender implementing **two** classic techniques:

1. **Content-Based Filtering** — recommends movies similar to a movie you liked, based on genre similarity (TF-IDF + cosine similarity).
2. **Collaborative Filtering** — recommends movies based on ratings from users with similar taste (user-based, cosine similarity on the user-item ratings matrix).

## Project Structure

```
movie_recommender/
├── data/
│   ├── movies.csv      # 30 movies with genres
│   └── ratings.csv      # 120 sample ratings from 15 users
├── recommender.py        # Main script (both algorithms)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python recommender.py
```

This runs a demo that:
- Shows 5 movies similar to "The Matrix" (content-based)
- Shows 5 movies recommended for User 1 based on similar users (collaborative)

## How It Works

### Content-Based Filtering
- Each movie's genres (e.g. `Action|Sci-Fi|Thriller`) are converted into a text vector using **TF-IDF**.
- **Cosine similarity** between movie vectors identifies the most similar movies.
- Given a movie title, it returns the top-N most similar movies.

### Collaborative Filtering
- Builds a **user-item matrix** (rows = users, columns = movies, values = ratings).
- Computes **user-user cosine similarity** to find users with similar taste.
- For a target user, it looks at what similar users rated highly (that the target user hasn't seen yet) and recommends the top-N, weighted by similarity.

## Using It in Your Own Code

```python
from recommender import load_data, ContentBasedRecommender, CollaborativeRecommender

movies, ratings = load_data()

# Content-based: "movies like X"
cb = ContentBasedRecommender(movies)
print(cb.recommend("Toy Story", top_n=5))

# Collaborative: "movies for user Y"
cf = CollaborativeRecommender(ratings, movies)
print(cf.recommend(user_id=3, top_n=5))
```

## Using Your Own Data

Replace `data/movies.csv` and `data/ratings.csv` with your own, keeping the same columns:
- `movies.csv`: `movieId, title, genres` (genres separated by `|`)
- `ratings.csv`: `userId, movieId, rating`

You can also swap in a real dataset like [MovieLens](https://grouplens.org/datasets/movielens/) (ml-latest-small) — just rename the files/columns to match, or update the file paths in `load_data()`.

## Extending This Project (ideas for your internship report)

- Switch collaborative filtering to **item-based** instead of user-based.
- Use **matrix factorization (SVD)** via the `surprise` library for better accuracy.
- Combine both techniques into a **hybrid recommender** (weighted average of both scores).
- Add a simple **Flask/Streamlit UI** so users can pick a movie/user from a dropdown.
- Evaluate with **RMSE/MAE** by splitting ratings into train/test sets.
