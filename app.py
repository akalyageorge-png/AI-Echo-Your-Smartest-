from flask import Flask, render_template, request, redirect, url_for, flash
import pickle

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Load model and vectorizer
with open('sentiment_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Simple in-memory user store (for demo only)
users = {}

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        uname = request.form['username']
        pwd = request.form['password']
        if uname in users and users[uname] == pwd:
            flash('Login successful!', 'success')
            return redirect(url_for('predict'))
        else:
            flash('Invalid credentials', 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        uname = request.form['username']
        pwd = request.form['password']
        if uname in users:
            flash('Username already exists!', 'warning')
            return redirect(url_for('register'))
        users[uname] = pwd
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    sentiment = None
    review = ""
    if request.method == 'POST':
        review = request.form['review']
        review_vect = vectorizer.transform([review])
        prediction = model.predict(review_vect)
        sentiment = prediction[0]
    return render_template('predict.html', sentiment=sentiment, review=review)

if __name__ == '__main__':
    app.run(debug=False)
