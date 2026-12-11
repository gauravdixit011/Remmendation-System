class HybridRecommender:
    def __init__(self, cf, cb, alpha=0.6):
        self.cf = cf
        self.cb = cb
        self.alpha = alpha  # weight for collaborative

    def recommend(self, user_id, liked_movie_ids, n=10):
        cf_recs = self.cf.recommend(user_id, n=n*3)
        cb_recs = []
        for mid in liked_movie_ids:
            cb_recs.extend(self.cb.similar_to(mid, n=n))

        excluded = set(liked_movie_ids)

        # Weighted score fusion
        scores = {}
        for i, mid in enumerate(cf_recs):
            if mid not in excluded:
                scores[mid] = scores.get(mid, 0) + self.alpha * (1 - i/len(cf_recs))
        for i, mid in enumerate(cb_recs):
            if mid not in excluded:
                scores[mid] = scores.get(mid, 0) + (1-self.alpha) * (1 - i/len(cb_recs))

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in ranked[:n]]