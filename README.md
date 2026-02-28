# 📧 Email Domain Fraud Detection

End-to-end machine learning project that detects fraudulent email domains using a reproducible binary classification pipeline and a production-ready FastAPI inference service.

---

## 🚀 Project Overview

This project builds a binary classifier to predict whether an `email_domain` is:

- `0` → Normal  
- `1` → Fraudulent  

The goal is to demonstrate real-world ML engineering practices including:

- Data validation & cleaning  
- Feature engineering  
- Reproducible training pipeline  
- Model evaluation & metric logging  
- Artifact persistence  
- API deployment with FastAPI & Uvicorn  

---

## 🧠 Problem Context

Fraudulent domains are often used in:

- Phishing campaigns  
- Spoofed emails  
- Account takeovers  
- Brand impersonation  

Machine learning can help automatically detect suspicious domain patterns to support fraud prevention systems.

---

## 🛠 Tech Stack

- Python 3.x  
- Pandas  
- Scikit-learn  
- FastAPI  
- Uvicorn  
- Joblib  

---

## 📂 Project Structure
.
├── data.csv
├── artifacts/
│ ├── model.joblib
│ └── model_metrics.json
├── src/
│ ├── api.py
│ └── utils.py
├── EmailDomainFraudDetection.ipynb
├── requirements.txt
└── README.md


---

## ⚙️ Installation

### 1️⃣ Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
```

'''bash
pip install pandas scikit-learn joblib fastapi uvicorn
'''

### Train the Model
#### Open and run the notebook:
- EmailDomainFraudDetection.ipynb

#### Make sure it generates the following files:
-   artifacts/model.joblib
-   artifacts/model_metrics.json
#### If artifacts/model.joblib does not exist, the API will fail to start.

## Run the App (UI + API)
```bash
uvicorn src.api:app --reload
```

### Open your browser:
```text
 http://127.0.0.1:8000```

