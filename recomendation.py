import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load book dataset
books_data = pd.read_csv(r"C:\Users\Acer\Pictures\Screenshots\coding\BOOK RECOMENDATION SYSTEM\books.csv")  # Change path to your CSV file

# Select relevant features
selected_features = ['genre', 'author', 'description', 'publisher', 'title']

# Fill missing values
for feature in selected_features:
    if feature in books_data.columns:
        books_data[feature] = books_data[feature].fillna('')
    else:
        print(f"Warning: '{feature}' not found in dataset.")

# Combine all selected features into a single string for each book
combined_features = (
    books_data['genre'] + ' ' +
    books_data['author'] + ' ' +
    books_data['description'] + ' ' +
    books_data['publisher']
)

# Vectorize the combined features
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)

# Compute cosine similarity
similarity = cosine_similarity(feature_vectors)

def recommend_books(book_name, books_data, similarity):
    book_titles = books_data['title'].tolist()

    # Find closest match for the given book name
    close_matches = difflib.get_close_matches(book_name, book_titles)
    if not close_matches:
        print("No close match found for your book. Please check the spelling.")
        return
    close_match = close_matches[0]
    print(f"Showing results for: {close_match}")

    # Get the index of the book
    book_index = books_data[books_data.title == close_match].index[0]

    # Get list of similar books
    similarity_scores = list(enumerate(similarity[book_index]))

    # Sort based on similarity score
    sorted_similar_books = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    print("\nBooks recommended for you:\n")
    count = 0
    for book in sorted_similar_books:
        idx = book[0]
        if idx == book_index:
            continue
        print(f"{count + 1}. {books_data.iloc[idx]['title']}")
        count += 1
        if count >= 20:
            break

# Take user input and recommend books
book_name = input("Enter your favourite book name: ")
recommend_books(book_name, books_data, similarity)
