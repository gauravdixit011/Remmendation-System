import pandas as pd
from flask import Flask, render_template, request
from models.collaborative import CollaborativeRecommender
from models.content_based import ContentRecommender
from models.hybrid import HybridRecommender
from models.evaluate import evaluate_offline

app = Flask(__name__)

# Load models at startup (once, shared across requests)
print("Loading data...")
movies = pd.read_csv('data/movies.csv')
ratings = pd.read_csv('data/ratings.csv')

print("Training models...")
cf = CollaborativeRecommender(ratings)
cb = ContentRecommender(movies)
hybrid = HybridRecommender(cf, cb, alpha=0.4)
metrics = evaluate_offline(hybrid, cf, ratings, k=10, n_users=100)
print(f"Metrics: {metrics}")

movie_lookup = movies.set_index('movieId')[['title', 'genres']].to_dict('index')

@app.route('/')
def index():
    sample = movies.sample(20)[['movieId', 'title', 'genres']].to_dict('records')
    return render_template('index.html', movies=sample, metrics=metrics)

@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = int(request.form.get('user_id', 1))
    liked = [int(m) for m in request.form.getlist('liked_movies')]
    recs = hybrid.recommend(user_id, liked, n=10)
    results = [
        {'movieId': m, **movie_lookup.get(m, {'title': 'Unknown', 'genres': ''})}
        for m in recs
    ]
    return render_template('results.html', recs=results, user_id=user_id, metrics=metrics)

@app.route('/health')
def health():
    return {'status': 'ok'}, 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)