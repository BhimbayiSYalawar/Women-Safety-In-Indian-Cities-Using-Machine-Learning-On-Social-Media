from flask import Flask, render_template, request
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Download VADER once if not already available
nltk.download('vader_lexicon')

# Sentiment Analyzer
sia = SentimentIntensityAnalyzer()

# Sample training data
texts = [
    "I feel very unsafe walking home alone at night.",
    "This area has frequent cases of harassment.",
    "There are no streetlights and it's completely dark.",
    "Police presence here is almost zero.",
    "I got mugged here last week.",
    "This neighborhood feels dangerous after sunset.",
    "It’s a peaceful and well-patrolled locality.",
    "The area is very safe, even late at night.",
    "No incidents or disturbances in this place.",
    "I always feel secure walking here.",
    "This is a quiet residential area with good security.",
    "I’ve never felt threatened here.",
]
labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)
model = LogisticRegression()
model.fit(X, labels)

@app.route('/')
def index():
    return render_template('index_insta.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    description = request.form['description']
    city = request.form['city']
    sentiment_scores = sia.polarity_scores(description)
    compound = sentiment_scores['compound']
    sentiment = 'Positive' if compound >= 0.05 else 'Negative' if compound <= -0.05 else 'Neutral'

    X_input = vectorizer.transform([description])
    prob = model.predict_proba(X_input)[0][1]
    safety_score = int((1 - prob) * 100)

    return render_template(
        'result.html',
        city=city,
        description=description,
        sentiment=sentiment,
        sentiment_score=compound,
        safety_score=safety_score
    )

if __name__ == '__main__':
    app.run(debug=True)