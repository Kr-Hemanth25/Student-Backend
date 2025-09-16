from flask import Flask, request, jsonify
import pandas as pd
import io
from pathlib import Path
import joblib
from sklearn.cluster import KMeans
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = Path(__file__).resolve().parent / 'models/student_score_model.pkl'

def persona_from_score(score: float) -> str:
    if score >= 85: return 'High Performer'
    if score >= 70: return 'Consistent Learner'
    if score >= 50: return 'Developing Learner'
    return 'Needs Support'

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/analyze")
def analyze():
    uploaded = request.files.get('file')
    if uploaded is None:
        return jsonify({"error": "file_missing"}), 400
    try:
        text = uploaded.stream.read().decode('utf-8', errors='ignore')
        df = pd.read_csv(io.StringIO(text))
    except Exception as e:
        return jsonify({"error": f"csv_parse_failed: {e}"}), 400

    numeric_cols = [c for c in ['comprehension','attention','focus','retention','engagement_time','assessment_score'] if c in df.columns]
    overview = {k: float(round(v,2)) for k,v in df[numeric_cols].mean(numeric_only=True).to_dict().items()}

    corr = df.corr(numeric_only=True)
    correlations = {}
    if 'assessment_score' in corr.columns:
        correlations = {k: float(round(v,3)) for k,v in corr['assessment_score'].sort_values(ascending=False).items()}

    personas = None
    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            needed = ['comprehension','attention','focus','retention','engagement_time']
            if all(c in df.columns for c in needed):
                preds = model.predict(df[needed].astype(float).values)
                personas = [persona_from_score(float(p)) for p in preds]
        except:
            personas = None

    if personas is None:
        needed = ['comprehension','attention','focus','retention','engagement_time']
        if all(c in df.columns for c in needed):
            km = KMeans(n_clusters=3, random_state=42, n_init=10)
            labels = km.fit_predict(df[needed].astype(float).values)
            mapping = {0:'High Performer',1:'Consistent Learner',2:'Developing Learner'}
            personas = [mapping.get(int(l), 'Persona') for l in labels]

    result = {
        "overview": overview,
        "correlations": correlations,
        "personas": personas,
        "count": int(len(df)),
        "columns": list(df.columns),
        "preview": df.to_dict(orient='records')
    }
    return jsonify(result)

@app.post("/predict")
def predict():
    payload = request.get_json(force=True, silent=True) or {}
    try:
        X = np.array([[float(payload.get(f,0)) for f in ['comprehension','attention','focus','retention','engagement_time']]])
    except:
        return jsonify({"error": "invalid_input"}), 400

    if MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
            score = float(model.predict(X)[0])
            persona = persona_from_score(score)
            return jsonify({"score": round(score,2), "persona": persona})
        except Exception as e:
            return jsonify({"error": f"prediction_failed: {e}"}), 500

    # fallback
    score = float(X.mean())
    return jsonify({"score": round(score,2), "persona": persona_from_score(score)})

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    from waitress import serve
    serve(app, host=host, port=port)
