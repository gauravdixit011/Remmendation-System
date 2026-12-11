import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

class CollaborativeRecommender:
    def __init__(self, ratings_df, n_factors=50):
        self.ratings = ratings_df
        self.n_factors = n_factors
        self._fit()

    def _fit(self):
        # Build user-item matrix
        self.user_ids = self.ratings['userId'].unique()
        self.movie_ids = self.ratings['movieId'].unique()
        user_idx = {u: i for i, u in enumerate(self.user_ids)}
        movie_idx = {m: i for i, m in enumerate(self.movie_ids)}

        rows = self.ratings['userId'].map(user_idx)
        cols = self.ratings['movieId'].map(movie_idx)
        vals = self.ratings['rating'].values

        self.matrix = csr_matrix(
            (vals, (rows, cols)),
            shape=(len(user_idx), len(movie_idx))
        ).toarray()

        # Mean-center and factorize with SVD
        user_means = np.true_divide(
            self.matrix.sum(1), (self.matrix != 0).sum(1)
        )
        user_means[user_means == 0] = 3.0  # cold start
        self.user_means = user_means

        centered = self.matrix.copy()
        centered[centered != 0] -= np.take(user_means, np.where(centered != 0)[0])
        
        U, sigma, Vt = svds(centered, k=self.n_factors)
        self.U = U
        self.sigma = sigma
        self.Vt = Vt
        self.predictions = np.dot(np.dot(U, np.diag(sigma)), Vt) + user_means[:, None]

    def recommend(self, user_id, n=10):
        if user_id not in self.user_ids:
            return []
        uidx = list(self.user_ids).index(user_id)
        scores = self.predictions[uidx]
        # Exclude already-rated
        rated = self.matrix[uidx] > 0
        scores[rated] = -np.inf
        top = np.argsort(scores)[-n:][::-1]
        return [self.movie_ids[i] for i in top]