from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ics import Calendar, Event
import io
from datetime import datetime

app = Flask(__name__)

sessions = pd.DataFrame([
    {"Title": "Introduction to Artificial Intelligence", "Tags": "AI, ML, Artificial Intelligence", "Time": "10:00-11:00"},
    {"Title": "Modern Web Development with React", "Tags": "Web Development, React, JavaScript", "Time": "11:00-12:00"},
    {"Title": "Cybersecurity Best Practices in 2025", "Tags": "Cybersecurity, Security, Hacking", "Time": "10:00-11:00"},
    {"Title": "Entrepreneurship and Startup Growth", "Tags": "Business, Startup, Entrepreneurship", "Time": "12:00-13:00"},
    {"Title": "Machine Learning for Healthcare", "Tags": "AI, ML, Healthcare", "Time": "11:00-12:00"},
    {"Title": "Career Networking Session", "Tags": "Networking, Career, Jobs", "Time": "13:00-14:00"},
])

recommended_agenda = []

def recommend_agenda(user_interests):
    global recommended_agenda
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sessions["Tags"].tolist() + [user_interests])

    user_vec = tfidf_matrix[-1]
    session_vecs = tfidf_matrix[:-1]

    similarities = cosine_similarity(user_vec, session_vecs).flatten()
    sessions["Similarity"] = similarities

    sorted_sessions = sessions.sort_values(by="Similarity", ascending=False)

    final_agenda = sorted_sessions.groupby("Time").head(1).sort_values("Time")

    recommended_agenda = final_agenda[["Title", "Time"]].to_dict(orient="records")
    return recommended_agenda

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    user_interests = request.json.get("interests", "")
    agenda = recommend_agenda(user_interests)
    return jsonify(agenda)

@app.route("/download", methods=["GET"])
def download_agenda():
    if not recommended_agenda:
        return "No agenda found. Please generate one first.", 400

    cal = Calendar()
    for item in recommended_agenda:
        e = Event()
        e.name = item["Title"]
        time_range = item["Time"].split("-")
        start_time = datetime.strptime(time_range[0], "%H:%M")
        end_time = datetime.strptime(time_range[1], "%H:%M")
        e.begin = start_time.strftime("%Y-%m-%d %H:%M:%S")
        e.end = end_time.strftime("%Y-%m-%d %H:%M:%S")
        cal.events.add(e)

    output = io.StringIO(str(cal))
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        mimetype="text/calendar",
        as_attachment=True,
        download_name="agenda.ics"
    )

if __name__ == "__main__":
    app.run(debug=True)
