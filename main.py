from flask import Flask, request, jsonify
import pandas as pd
import io
from pathlib import Path
import json

try:
    import joblib
    from sklearn.cluster import KMeans
except Exception:
    joblib = None
    KMeans = None

app = Flask(__name__)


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
    try:
        uploaded = request.files.get('file')
        if uploaded is None:
            return jsonify({"error": "file_missing"}), 400
        text = uploaded.stream.read().decode('utf-8', errors='ignore')
        df = pd.read_csv(io.StringIO(text))
    except Exception as e:
        return jsonify({"error": f"csv_parse_failed: {e}"}), 400

    numeric_cols = [c for c in ['comprehension','attention','focus','retention','engagement_time','assessment_score'] if c in df.columns]
    overview = { k: float(round(v,2)) for k,v in df[numeric_cols].mean(numeric_only=True).to_dict().items() }

    corr = df.corr(numeric_only=True)
    correlations = {}
    if 'assessment_score' in corr.columns:
        series = corr['assessment_score'].sort_values(ascending=False)
        correlations = { k: float(round(v,3)) for k,v in series.items() }

    personas = None
    model_path = Path(__file__).resolve().parent.parent / 'student_score_model.pkl'
    if joblib is not None and model_path.exists():
        try:
            model = joblib.load(model_path)
            needed = ['comprehension','attention','focus','retention','engagement_time']
            if all(c in df.columns for c in needed):
                preds = model.predict(df[needed].astype(float).values)
                personas = [ persona_from_score(float(p)) for p in preds ]
        except Exception:
            personas = None
    if personas is None and KMeans is not None:
        needed = ['comprehension','attention','focus','retention','engagement_time']
        if all(c in df.columns for c in needed):
            km = KMeans(n_clusters=3, random_state=42, n_init=10)
            labels = km.fit_predict(df[needed].astype(float).values)
            mapping = {0:'High Performer',1:'Consistent Learner',2:'Developing Learner'}
            personas = [ mapping.get(int(l), 'Persona') for l in labels ]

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
    try:
        payload = request.get_json(force=True, silent=True) or {}
        comp = float(payload.get('comprehension', 0))
        attn = float(payload.get('attention', 0))
        focus = float(payload.get('focus', 0))
        reten = float(payload.get('retention', 0))
        engage = float(payload.get('engagement_time', 0))
    except Exception:
        return jsonify({"error": "invalid_input"}), 400

    model_path = Path(__file__).resolve().parent.parent / 'student_score_model.pkl'
    if joblib is None or not model_path.exists():
        score = round((comp + attn + focus + reten + engage) / 5.0, 2)
        return jsonify({"score": score, "persona": persona_from_score(score)})

    try:
        model = joblib.load(model_path)
        import numpy as np
        X = np.array([[comp, attn, focus, reten, engage]], dtype=float)
        y = float(model.predict(X)[0])
        return jsonify({"score": round(y,2), "persona": persona_from_score(y)})
    except Exception as e:
        return jsonify({"error": f"prediction_failed: {e}"}), 500



if __name__ == "__main__":
    import os
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    try:
        from waitress import serve
        serve(app, host=host, port=port)
    except Exception:
        app.run(host=host, port=port)