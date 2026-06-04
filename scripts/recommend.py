import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("data/movies.csv")

movies['overview'] = movies['overview'].fillna('')

tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(movies['overview'])

similarity = cosine_similarity(tfidf_matrix)

def recommend(movie_name):
    try:
        movie_index = movies[movies['title'] == movie_name].index[0]

        similarity_scores = list(enumerate(similarity[movie_index]))

        sorted_movies = sorted(
            similarity_scores,
            key=lambda x: x[1],
            reverse=True
        )

        print(f"\nRecommended Movies for {movie_name}:\n")

        for movie in sorted_movies[1:6]:
            print(movies.iloc[movie[0]].title)

    except IndexError:
        print("Movie not found.")

movie = input("Enter Movie Name: ")
recommend(movie)