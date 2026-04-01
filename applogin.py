import json
import sqlite3
import os
import time
import datetime
from pathlib import Path

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from eye_tracking import EyeTracker

import joblib
import pandas as pd


app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).parent.resolve()

USERS_DB = BASE_DIR / "users.db"
HEALTH_DB = BASE_DIR / "health.db"
RECORD_DB = BASE_DIR / "records.db"
GAMES_DB = BASE_DIR / "cognitive_games_results.db"

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# -------------------------
# LOAD MODELS
# -------------------------

try:
    memory_model = joblib.load("cognitive_memory_model.pkl")
except:
    memory_model = None

try:
    voice_model = joblib.load("cognitive_model.pkl")
    encoder = joblib.load("label_encoder.pkl")
except:
    voice_model = None
    encoder = None


# -------------------------
# DATABASE INIT
# -------------------------

def init_users():

    conn = sqlite3.connect(USERS_DB)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    email TEXT,
    age INTEGER,
    password TEXT
    )
    """)

    conn.commit()
    conn.close()


def init_health():

    conn = sqlite3.connect(HEALTH_DB)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS health_data(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER,
    gender TEXT,
    sleep INTEGER,
    stress TEXT,
    diet TEXT,
    screen_time INTEGER,
    exercise TEXT,
    symptoms TEXT
    )
    """)

    conn.commit()
    conn.close()


def init_voice():

    conn = sqlite3.connect(RECORD_DB)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS recordings(

    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER,
    transcript TEXT,
    risk_level TEXT,
    confidence REAL

    )
    """)

    conn.commit()
    conn.close()


def init_memory():

    conn = sqlite3.connect(GAMES_DB)

    conn.execute("""
    CREATE TABLE IF NOT EXISTS game_results(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    patient_name TEXT,
    number_score REAL,
    image_score REAL,
    stroop_score REAL,
    trail_score REAL,
    odd_score REAL,
    overall_score REAL,
    overall_category TEXT
    )
    """)

    conn.commit()
    conn.close()


init_users()
init_health()
init_voice()
init_memory()

# -------------------------
# PAGES
# -------------------------

@app.route("/")
def login_page():
    return render_template("login.html")


@app.route("/register.html")
def register_page():
    return render_template("register.html")


@app.route("/homepage.html")
def homepage():
    return render_template("homepage.html")


@app.route("/memory_game.html")
def memory_page():
    return render_template("memory_game.html")


@app.route("/voicestyle.html")
def voice_page():
    return render_template("voicestyle.html")


@app.route("/index.html")
def eye_page():
    return render_template("index.html")


@app.route("/health")
def health_page():
    return render_template("health_form.html")


# -------------------------
# LOGIN
# -------------------------

@app.route("/register", methods=["POST"])
def register():

    data = request.get_json()

    conn = sqlite3.connect(USERS_DB)

    conn.execute(
        "INSERT INTO users(name,email,age,password) VALUES(?,?,?,?)",
        (data["name"],data["email"],data["age"],data["password"])
    )

    conn.commit()
    conn.close()

    return jsonify({"status":"success"})


@app.route("/login", methods=["POST"])
def login():

    data = request.get_json()

    conn = sqlite3.connect(USERS_DB)

    cur = conn.execute(
        "SELECT name,email,age FROM users WHERE email=? AND password=?",
        (data["email"],data["password"])
    )

    user = cur.fetchone()

    conn.close()

    if user:

        return jsonify({
            "status":"success",
            "name":user[0],
            "email":user[1],
            "age":user[2]
        })

    return jsonify({"status":"fail"})


# -------------------------
# HEALTH FORM
# -------------------------

@app.route("/submit", methods=["POST"])
def submit():

    conn = sqlite3.connect(HEALTH_DB)

    conn.execute("""
    INSERT INTO health_data
    (name,age,gender,sleep,stress,diet,screen_time,exercise,symptoms)
    VALUES (?,?,?,?,?,?,?,?,?)
    """,(
        request.form["name"],
        request.form["age"],
        request.form["gender"],
        request.form["sleep"],
        request.form["stress"],
        request.form["diet"],
        request.form["screen_time"],
        request.form["exercise"],
        request.form["symptoms"]
    ))

    conn.commit()
    conn.close()

    return "Saved"


# -------------------------
# MEMORY GAME
# -------------------------

@app.route("/api/save_full_result", methods=["POST"])
def save_full_result():

    data = request.get_json()

    patient_name = data.get("patientName","Anonymous")

    number_score=float(data["numberScore"])
    image_score=float(data["imageScore"])
    stroop_score=float(data["stroopScore"])
    trail_score=float(data["trailScore"])
    odd_score=float(data["oddScore"])

    overall=(number_score+image_score+stroop_score+trail_score+odd_score)/5

    category="Normal"

    if memory_model is not None:

        df=pd.DataFrame([[number_score,image_score,stroop_score,trail_score,odd_score]],
        columns=["number_score","image_score","stroop_score","trail_score","odd_score"])

        category=memory_model.predict(df)[0]

    conn=sqlite3.connect(GAMES_DB)

    conn.execute("""
    INSERT INTO game_results
    (created_at,patient_name,number_score,image_score,stroop_score,trail_score,odd_score,overall_score,overall_category)
    VALUES (?,?,?,?,?,?,?,?,?)
    """,(
        datetime.datetime.now().isoformat(),
        patient_name,
        number_score,
        image_score,
        stroop_score,
        trail_score,
        odd_score,
        overall,
        category
    ))

    conn.commit()
    conn.close()

    return jsonify({
        "status":"ok",
        "overallScore":overall,
        "category":category
    })


# -------------------------
# VOICE ANALYSIS
# -------------------------

@app.route("/upload", methods=["POST"])
def upload():

    # -------- GET REAL DATA FROM FRONTEND --------
    transcript = request.form.get("transcript","")

    filler_count = float(request.form.get("filler_count",0))
    repetitions = float(request.form.get("consecutive_reps",0))
    total_pauses = float(request.form.get("total_pauses",0))
    long_pauses = float(request.form.get("long_pauses",0))
    avg_pause = float(request.form.get("avg_pause_ms",0))
    syllables = float(request.form.get("syllable_count",0))
    stress = float(request.form.get("stress",0))

    words = transcript.lower().split()
    total_words = len(words)

    speech_rate = total_words / 10 if total_words else 0

    pause_ratio = total_pauses / max(total_words,1)
    repetition_rate = repetitions / max(total_words,1)
    vocab_diversity = len(set(words)) / max(total_words,1)
    speech_duration = total_words / 2

    # -------- ML MODEL --------
    if voice_model is not None:

        features = pd.DataFrame([{
            "filler_count": filler_count,
            "total_pauses": total_pauses,
            "long_pauses": long_pauses,
            "avg_pause_ms": avg_pause,
            "consecutive_reps": repetitions,
            "syllable_count": syllables,
            "stress": stress,
            "speech_rate": speech_rate,
            "pause_ratio": pause_ratio,
            "repetition_rate": repetition_rate,
            "vocab_diversity": vocab_diversity,
            "speech_duration": speech_duration
        }])

        prediction = voice_model.predict(features)[0]
        risk = encoder.inverse_transform([prediction])[0]

        probabilities = voice_model.predict_proba(features)[0]
        confidence = float(max(probabilities))

    else:
        risk = "Unknown"
        confidence = 0

    # -------- COGNITIVE SCORE --------
    cognitive_score = round(confidence * 100, 2)

    # -------- SAVE FULL DATA --------
    conn = sqlite3.connect(RECORD_DB)

    conn.execute("""
    INSERT INTO recordings(
        created_at, transcript,
        filler, repetition,
        total_pauses, long_pauses, avg_pause,
        speech_rate, risk, confidence
    )
    VALUES (?,?,?,?,?,?,?,?,?,?)
    """, (
        int(time.time()),
        transcript,
        filler_count,
        repetitions,
        total_pauses,
        long_pauses,
        avg_pause,
        speech_rate,
        risk,
        confidence
    ))

    conn.commit()
    conn.close()

    # -------- RESPONSE --------
    return jsonify({
        "risk_level": risk,
        "confidence": round(confidence*100,2),
        "cognitive_score": cognitive_score,
        "analysis": {
            "filler_count": filler_count,
            "repetition": repetitions,
            "total_pauses": total_pauses
        }
    })
@app.route("/receive_iris", methods=["POST"])
def receive_iris():
    try:
        data = request.get_json()

        def safe_float(v):
            try:
                return float(v)
            except:
                return 0.0

        # Get values from frontend
        iris_score = safe_float(data.get("iris_score"))
        blink = safe_float(data.get("blinkRate"))
        fixation = safe_float(data.get("fixation"))
        pursuit = safe_float(data.get("smoothPursuit"))

        record = {
            "date": datetime.datetime.now().isoformat(),
            "iris_score": iris_score,
            "blinkRate": blink,
            "fixation": fixation,
            "smoothPursuit": pursuit
        }

        file_path = "participants.json"

        # Load existing
        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                try:
                    participants = json.load(f)
                except:
                    participants = []
        else:
            participants = []

        # Append
        participants.append(record)

        # Save
        with open(file_path, "w") as f:
            json.dump(participants, f, indent=4)

        print("✅ Iris saved:", record)

        return jsonify({"status": "success"})

    except Exception as e:
        print("❌ Iris save error:", e)
        return jsonify({"status": "error"})

def disease_analysis(memory_data, voice_data, eye_data):

    diseases = {
        "Alzheimer": 0,
        "Dementia": 0,
        "MCI": 0,
        "Parkinson": 0,
        "Attention Disorder": 0
    }

    # MEMORY
    diseases["Alzheimer"] += (100 - memory_data.get("number",0)*100) * 0.3
    diseases["Dementia"] += (100 - memory_data.get("image",0)*100) * 0.3
    diseases["MCI"] += (100 - memory_data.get("stroop",0)*100) * 0.4
    diseases["Dementia"] += (100 - memory_data.get("trail",0)*100) * 0.2
    diseases["MCI"] += (100 - memory_data.get("odd",0)*100) * 0.2

    # VOICE
    diseases["Alzheimer"] += voice_data.get("repetition",0) * 5
    diseases["MCI"] += voice_data.get("filler",0) * 4
    diseases["Parkinson"] += voice_data.get("long_pauses",0) * 6
    diseases["Attention Disorder"] += voice_data.get("total_pauses",0) * 3

    # EYE
    diseases["Attention Disorder"] += (100 - eye_data.get("fixation",0)*100) * 0.5
    diseases["Parkinson"] += (100 - eye_data.get("pursuit",0)*20) * 0.5
    diseases["MCI"] += eye_data.get("blink",0) * 1.5

    for d in diseases:
        diseases[d] = min(100, round(diseases[d],2))

    final = max(diseases, key=diseases.get)
    confidence = diseases[final]

    return diseases, final, confidence

@app.route("/run_eye_test")
def run_eye_test():

    tracker = EyeTracker()
    result = tracker.process()

    # Save same as before
    file_path = "participants.json"

    if os.path.exists(file_path):
        with open(file_path) as f:
            data = json.load(f)
    else:
        data = []

    result["date"] = datetime.datetime.now().isoformat()
    data.append(result)

    with open(file_path,"w") as f:
        json.dump(data,f,indent=4)

    return jsonify(result)
# -------------------------
# DASHBOARD
# -------------------------

@app.route("/dashboard_data")
def dashboard():

    memory_score = 0
    voice_score = 0
    eye_score = 0

    memory_data = {}
    voice_data = {}
    eye_data = {}

    # -------- MEMORY --------
    conn = sqlite3.connect(GAMES_DB)
    mem = conn.execute("SELECT * FROM game_results ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()

    if mem:
        memory_score = mem[8] * 100
        memory_data = {
            "number": mem[3],
            "image": mem[4],
            "stroop": mem[5],
            "trail": mem[6],
            "odd": mem[7]
        }

    # -------- VOICE --------
    conn = sqlite3.connect(RECORD_DB)
    voc = conn.execute("SELECT * FROM recordings ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()

    if voc:
        voice_score = voc[10] * 100
        voice_data = {
            "filler": voc[3],
            "repetition": voc[4],
            "total_pauses": voc[5],
            "long_pauses": voc[6],
            "avg_pause": voc[7],
            "speech_rate": voc[8]
        }

    # -------- EYE --------
    def safe_float(v):
        try:
            return float(v)
        except:
            return 0.0

    if os.path.exists("participants.json"):
        with open("participants.json") as f:
            participants = json.load(f)

        if participants:
            last = participants[-1]

            eye_score = safe_float(last.get("iris_score"))

            eye_data = {
                "blink": safe_float(last.get("blinkRate")),
                "fixation": safe_float(last.get("fixation")),
                "pursuit": safe_float(last.get("smoothPursuit"))
            }

    # -------- AI --------
    diseases, final_disease, confidence = disease_analysis(
        memory_data, voice_data, eye_data
    )

    final_score = round((memory_score + voice_score + eye_score) / 3, 2)

    insights = []

    if memory_score < 60:
        insights.append("Memory decline detected")

    if voice_score < 60:
        insights.append("Speech irregularities detected")

    if eye_score < 60:
        insights.append("Attention instability detected")

    return jsonify({
        "memory": memory_score,
        "voice": voice_score,
        "eye": eye_score,
        "final": final_score,
        "diseases": diseases,
        "primary_disease": final_disease,
        "confidence": confidence,
        "insights": insights
    })

# -------------------------
# HISTORY
# -------------------------

@app.route("/history")
def history():

    history = []

    # ---------------- MEMORY RESULTS ----------------
    try:
        conn = sqlite3.connect(GAMES_DB)

        rows = conn.execute("""
        SELECT created_at, overall_score
        FROM game_results
        ORDER BY id DESC
        LIMIT 10
        """).fetchall()

        conn.close()

        for r in rows:

            history.append({
                "date": str(r[0]),
                "memory": round(r[1] * 100, 2),
                "voice": None,
                "eye": None
            })

    except Exception as e:
        print("Memory history error:", e)


    # ---------------- VOICE RESULTS ----------------
    try:
        conn = sqlite3.connect(RECORD_DB)

        rows = conn.execute("""
        SELECT created_at, confidence
        FROM recordings
        ORDER BY id DESC
        LIMIT 10
        """).fetchall()

        conn.close()

        for r in rows:

            history.append({
                "date": str(r[0]),
                "memory": None,
                "voice": round(r[1] * 100, 2) if r[1] else None,
                "eye": None
            })

    except Exception as e:
        print("Voice history error:", e)


    # ---------------- EYE RESULTS ----------------
    try:

        if os.path.exists("participants.json"):

            with open("participants.json","r") as f:
                participants = json.load(f)

            for p in participants[-10:]:

                # Safe float conversion
                def safe_float(v):
                    try:
                        return float(v)
                    except:
                        return 0.0

                blink = safe_float(p.get("blinkRate"))
                fixation = safe_float(p.get("fixation"))
                pursuit = safe_float(p.get("smoothPursuit"))

                eye_score = round(
                    (fixation * 60) +
                    (pursuit * 20) +
                    (min(blink,20) * 2),
                    2
                )

                # Keep score under 100
                eye_score = min(100, eye_score)

                date_value = p.get("date")
                if not date_value:
                    date_value = datetime.datetime.now().isoformat()

                history.append({
                    "date": str(date_value),
                    "memory": None,
                    "voice": None,
                    "eye": eye_score
                })

    except Exception as e:
        print("Eye history error:", e)


    # ---------------- SORT BY DATE ----------------
    history = sorted(history, key=lambda x: x["date"], reverse=True)

    return jsonify(history)

# -------------------------
# REPORTS
# -------------------------

@app.route("/reports/<filename>")
def download_report(filename):

    return send_from_directory(REPORT_DIR,filename)


# -------------------------
# START SERVER
# -------------------------

if __name__=="__main__":

    print("Server running http://127.0.0.1:5000")

    app.run(debug=True)