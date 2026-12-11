import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ContentRecommender:
    def __init__(self, movies_df):
        self.movies = movies_df.reset_index(drop=True)
        self.movies['genres'] = self.movies['genres'].str.replace('|', ' ', regex=False)
        tfidf = TfidfVectorizer()
        self.matrix = tfidf.fit_transform(self.movies['genres'])
        self.sim = cosine_similarity(self.matrix)

    def similar_to(self, movie_id, n=10):
        if movie_id not in self.movies['movieId'].values:
            return []
        idx = self.movies.index[self.movies['movieId'] == movie_id][0]
        scores = list(enumerate(self.sim[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]
        return [self.movies.iloc[i]['movieId'] for i, _ in scores]