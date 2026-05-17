from flask import Flask, render_template, request
import pandas as pd
import pickle
import ast

app = Flask(__name__)

# Load dataset
movies_data = pd.read_csv('data/movies.csv')

# Load ML model files
movies = pickle.load(open('model/movies.pkl', 'rb'))
similarity = pickle.load(open('model/similarity.pkl', 'rb'))

# Keep useful columns
movies_data = movies_data[['title', 'genres']]

movies_data.dropna(inplace=True)

# Convert genres
def convert(obj):

    genre_list = []

    for item in ast.literal_eval(obj):

        genre_list.append(item['name'])

    return genre_list

movies_data['genres'] = movies_data['genres'].apply(convert)

# Movie recommendation function
def recommend(movie_name):

    movie_name = movie_name.lower()

    movie_list = movies[movies['title'].str.lower() == movie_name]

    if movie_list.empty:
        return ["Movie not found"]

    movie_index = movie_list.index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for movie in movies_list:

        recommended_movies.append(
            movies.iloc[movie[0]].title
        )

    return recommended_movies


# Genre recommendation function
def recommend_by_genre(user_genre):

    recommended_movies = []

    for index, row in movies_data.iterrows():

        genres = [g.lower() for g in row['genres']]

        if user_genre.lower() in genres:

            recommended_movies.append(row['title'])

    return recommended_movies[:10]


@app.route('/', methods=['GET', 'POST'])
def home():

    movie_recommendations = []
    genre_recommendations = []

    if request.method == 'POST':

        # Movie recommendation
        if 'movie' in request.form:

            movie_name = request.form['movie']

            movie_recommendations = recommend(movie_name)

        # Genre recommendation
        elif 'genre' in request.form:

            genre = request.form['genre']

            genre_recommendations = recommend_by_genre(genre)

    return render_template(
        'index.html',
        movie_recommendations=movie_recommendations,
        genre_recommendations=genre_recommendations
    )


if __name__ == '__main__':

    app.run(debug=True)