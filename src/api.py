from pathlib import Path
import joblib
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse

APP_TITLE = "Email Domain Fraud Detection"
MODEL_PATH = Path("artifacts/model.joblib")

app = FastAPI(title=APP_TITLE)

model = None

@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Train the model first and save it to artifacts/model.joblib"
        )
    model = joblib.load(MODEL_PATH)


def predict_one(email_domain: str):
    """
    Uses the saved sklearn Pipeline (preprocessing + vectorizer + classifier),
    so training/inference preprocessing stays consistent.
    """
    email_domain = (email_domain or "").strip()

    if not email_domain:
        return {"error": "email_domain must be a non-empty string"}

    # model expects iterable
    pred = int(model.predict([email_domain])[0])

    fraud_proba = None
    if hasattr(model, "predict_proba"):
        fraud_proba = float(model.predict_proba([email_domain])[:, 1][0])

    return {
        "email_domain": email_domain,
        "prediction": pred,
        "prediction_label": "fraudulent" if pred == 1 else "normal",
        "fraud_probability": fraud_proba
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return f"""
    <html>
      <head>
        <title>{APP_TITLE}</title>
        <style>
          body {{ font-family: Arial, sans-serif; max-width: 680px; margin: 40px auto; }}
          input {{ width: 100%; padding: 10px; font-size: 16px; }}
          button {{ padding: 10px 16px; font-size: 16px; margin-top: 10px; }}
          .box {{ margin-top: 20px; padding: 12px; border: 1px solid #ddd; border-radius: 8px; }}
          code {{ background: #f6f6f6; padding: 2px 6px; border-radius: 4px; }}
        </style>
      </head>
      <body>
        <h1>{APP_TITLE}</h1>
        <p>Enter one <code>email_domain</code> to get a prediction and fraud probability.</p>

        <form action="/predict" method="post">
          <input name="email_domain" placeholder="@marketflow.novara" />
          <button type="submit">Predict</button>
        </form>

        <div class="box">
          <p><b>Try examples:</b></p>
          <ul>
            <li>@marketflow.novara</li>
            <li>@paypaI-security.com</li>
            <li>@secure-login.verify-update.net</li>
          </ul>
        </div>
      </body>
    </html>
    """


@app.post("/predict", response_class=HTMLResponse)
def predict_form(email_domain: str = Form(...)):
    result = predict_one(email_domain)

    if "error" in result:
        return f"<h3>Error:</h3><p>{result['error']}</p><p><a href='/'>Go back</a></p>"

    proba_text = "N/A"
    if result["fraud_probability"] is not None:
        proba_text = f"{result['fraud_probability']:.4f}"

    return f"""
    <html>
      <head><title>{APP_TITLE} - Result</title></head>
      <body style="font-family: Arial, sans-serif; max-width: 680px; margin: 40px auto;">
        <h2>Prediction Result</h2>
        <p><b>Input:</b> <code>{result['email_domain']}</code></p>
        <p><b>Prediction:</b> {result['prediction']} ({result['prediction_label']})</p>
        <p><b>Fraud probability:</b> {proba_text}</p>
        <p><a href="/">Try another</a></p>
      </body>
    </html>
    """


@app.post("/predict_json")
def predict_json(payload: dict):
    email_domain = payload.get("email_domain", "")
    result = predict_one(email_domain)

    if "error" in result:
        return JSONResponse(status_code=400, content=result)

    return result