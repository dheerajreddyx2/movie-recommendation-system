import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# 1. LOAD REAL DATASETS (MovieLens)
# ---------------------------------------------------------
print("Loading and preparing datasets (this might take a few seconds)...")

# Load based on your exact folder structure in the image
movies_df = pd.read_csv("data/movies.csv")
ratings_df = pd.read_csv("data/ratings.csv")

# Clean column names to match the logic
movies_df.rename(columns={"movieId": "movie_id"}, inplace=True)
ratings_df.rename(columns={"userId": "user_id", "movieId": "movie_id"}, inplace=True)

# Replace pipe '|' with space in genres for the TF-IDF vectorizer
movies_df['genres'] = movies_df['genres'].str.replace('|', ' ', regex=False)

# Optimize memory: Only include movies rated at least 20 times
rating_counts = ratings_df['movie_id'].value_counts()
popular_movies = rating_counts[rating_counts >= 20].index
ratings_df = ratings_df[ratings_df['movie_id'].isin(popular_movies)]
movies_df = movies_df[movies_df['movie_id'].isin(popular_movies)]


# ---------------------------------------------------------
# 2. CONTENT-BASED FILTERING
# ---------------------------------------------------------
class ContentBasedRecommender:
    def __init__(self, movies_df):
        self.movies_df = movies_df.reset_index(drop=True)
        self.similarity_matrix = None
        self._build_model()

    def _build_model(self):
        tfidf = TfidfVectorizer(stop_words="english")
        tfidf_matrix = tfidf.fit_transform(self.movies_df["genres"])
        self.similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)

    def recommend(self, title, top_n=5):
        if title not in self.movies_df["title"].values:
            return f"Movie '{title}' not found."

        idx = self.movies_df[self.movies_df["title"] == title].index[0]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]

        recommendations = []
        for movie_idx, score in sim_scores:
            recommendations.append({
                "Title": self.movies_df.iloc[movie_idx]["title"],
                "Genres": self.movies_df.iloc[movie_idx]["genres"],
                "Similarity": round(score, 3)
            })
        return pd.DataFrame(recommendations)


# ---------------------------------------------------------
# 3. ITEM-BASED COLLABORATIVE FILTERING
# ---------------------------------------------------------
class CollaborativeRecommender:
    def __init__(self, ratings_df, movies_df):
        self.ratings_df = ratings_df
        self.movies_df = movies_df
        self.item_similarity_df = None
        self._build_model()

    def _build_model(self):
        merged = pd.merge(self.ratings_df, self.movies_df, on="movie_id")
        user_item_matrix = merged.pivot_table(index="title", columns="user_id", values="rating").fillna(0)
        item_sim = cosine_similarity(user_item_matrix)
        self.item_similarity_df = pd.DataFrame(item_sim, index=user_item_matrix.index, columns=user_item_matrix.index)

    def recommend(self, title, top_n=5):
        if title not in self.item_similarity_df.columns:
            return f"Movie '{title}' not found in ratings."

        sim_scores = self.item_similarity_df[title].sort_values(ascending=False)
        recommendations = sim_scores.drop(title).head(top_n).reset_index()
        recommendations.columns = ["Title", "Similarity Score"]
        recommendations["Similarity Score"] = recommendations["Similarity Score"].round(3)
        return recommendations


# ---------------------------------------------------------
# 4. EXECUTION DEMO
# ---------------------------------------------------------
if __name__ == "__main__":
    print("\n=== MOVIE RECOMMENDATION SYSTEM ===")
    
    print("\n1. Content-Based Recommendations for 'Toy Story (1995)':")
    cb_recommender = ContentBasedRecommender(movies_df)
    cb_results = cb_recommender.recommend("Toy Story (1995)", top_n=5)
    print(cb_results.to_string(index=False))

    print("\n" + "="*55)

    print("\n2. Collaborative Filtering Recommendations for 'Matrix, The (1999)':")
    cf_recommender = CollaborativeRecommender(ratings_df, movies_df)
    cf_results = cf_recommender.recommend("Matrix, The (1999)", top_n=5)
    print(cf_results.to_string(index=False))