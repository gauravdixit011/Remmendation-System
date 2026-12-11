import numpy as np

def precision_at_k(recommended, relevant, k):
    rec_k = set(recommended[:k])
    return len(rec_k & set(relevant)) / k

def recall_at_k(recommended, relevant, k):
    rec_k = set(recommended[:k])
    return len(rec_k & set(relevant)) / max(len(relevant), 1)

def rmse(predicted, actual):
    return np.sqrt(np.mean((np.array(predicted) - np.array(actual)) ** 2))

def coverage(all_recs, all_items):
    return len(set(all_recs)) / len(all_items)

def evaluate_offline(hybrid, cf, ratings_df, k=10, n_users=200):
    """Train/test split evaluation."""
    from sklearn.model_selection import train_test_split
    train, test = train_test_split(ratings_df, test_size=0.2, random_state=42)

    precisions, recalls = [], []
    sample_users = test['userId'].unique()[:n_users]

    for uid in sample_users:
        relevant = test[(test['userId']==uid) & (test['rating']>=4)]['movieId'].tolist()
        if not relevant:
            continue
        liked = train[train['userId']==uid]['movieId'].head(3).tolist()
        recs = hybrid.recommend(uid, liked, n=k)
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))

    return {
        'precision@k': float(np.mean(precisions)),
        'recall@k': float(np.mean(recalls)),
        'n_evaluated_users': len(precisions),
    }