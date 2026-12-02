# NextStep AI — Career Intelligence & Guidance Platform

Streamlit web application for **NextStep AI**:

- `app.py` — Attractive Streamlit UI (resume upload, DistilBERT classification, skill pills, semantic job matching, Gemini roadmap, and RAG career mentor chat)
- `core.py` — Model loading, preprocessing, skill extraction, job recommendation, RAG retrieval, and Gemini integration
- `requirements.txt` — Python dependencies
- `.streamlit/config.toml` — Theme configuration
- `.gitattributes` — Git LFS rules so large model weights (`*.safetensors`, `*.pt`, `*.pkl`) can be pushed to GitHub

---

## Deploy via GitHub + Streamlit Community Cloud (Free 24/7 Website)

### Step 1: Export your trained model & job data from Google Colab
Run this in a new cell at the bottom of your Colab notebook:

```python
import os, joblib, torch

EXPORT_DIR = "/content/drive/MyDrive/nextstep_ai_app"
os.makedirs(EXPORT_DIR, exist_ok=True)

trainer.save_model(f"{EXPORT_DIR}/nextstep_distilbert_clf")
tokenizer.save_pretrained(f"{EXPORT_DIR}/nextstep_distilbert_clf")
joblib.dump(le, f"{EXPORT_DIR}/label_encoder.joblib")
jobs_pool[["jobtitle", "company", "joblocation_address", "experience", "extracted_skills", "job_text"]].to_pickle(f"{EXPORT_DIR}/jobs_pool.pkl")
torch.save(job_embeddings.cpu(), f"{EXPORT_DIR}/job_embeddings.pt")
print("Exported all artifacts to:", EXPORT_DIR)
```

Download the `nextstep_ai_app` folder from Google Drive (`MyDrive/nextstep_ai_app/`) and copy its contents (`nextstep_distilbert_clf/`, `label_encoder.joblib`, `jobs_pool.pkl`, `job_embeddings.pt`) directly into this project folder (`C:\Users\vinod\.gemini\antigravity\scratch\nextstep-ai\`).

### Step 2: Create a GitHub repository & push
1. Go to https://github.com/new, enter a repository name (for example `nextstep-ai`), keep it **Public**, and click **Create repository** (do not initialize with README).
2. In this folder, run the commands GitHub shows (or ask your assistant to push after you paste your repo URL):

```powershell
git add .
git commit -m "Add exported DistilBERT model and job embeddings"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/nextstep-ai.git
git push -u origin main
```

### Step 3: Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Choose:
   - **Repository:** `<YOUR_USERNAME>/nextstep-ai`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings → Secrets** and paste:

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

5. Click **Deploy!** Wait a few minutes for dependencies to install, and your app will be live on a permanent `https://...streamlit.app` URL.
