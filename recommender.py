import pandas as pd
import pickle

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv('data/movies.csv')

print(movies.columns)

# Keep required columns
movies = movies[['title', 'overview', 'genres']]

# Remove null values
movies.dropna(inplace=True)

# Create tags
movies['tags'] = (
    movies['overview'].fillna('') +
    " " +
    movies['genres'].fillna('')
)

# Lowercase
movies['tags'] = movies['tags'].apply(lambda x: x.lower())

# Vectorization
cv = CountVectorizer(
    max_features=5000,
    stop_words='english'
)

vectors = cv.fit_transform(movies['tags']).toarray()

# Similarity matrix
similarity = cosine_similarity(vectors)

# Save files
pickle.dump(movies, open('model/movies.pkl', 'wb'))
pickle.dump(similarity, open('model/similarity.pkl', 'wb'))

print("Model created successfully!")