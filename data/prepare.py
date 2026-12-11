# data/prepare.py
import pandas as pd

ratings = pd.read_csv('data/ratings.csv')
movies = pd.read_csv('data/movies.csv')

# Keep top 2000 most-rated movies
top_movies = ratings['movieId'].value_counts().head(2000).index
ratings = ratings[ratings['movieId'].isin(top_movies)]
movies = movies[movies['movieId'].isin(top_movies)]

ratings.to_csv('data/ratings.csv', index=False)
movies.to_csv('data/movies.csv', index=False)