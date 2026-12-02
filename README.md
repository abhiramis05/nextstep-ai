# 🚀 NextStep AI — Career Intelligence & Guidance Platform

**NextStep AI** is an end-to-end AI-powered career guidance web application built with **Streamlit**, **DistilBERT**, **Sentence Transformers**, **RAG (Retrieval-Augmented Generation)**, and **Google Gemini**.

Upload a resume (`.pdf`, `.docx`, or `.txt`) or paste resume text to classify your career domain, extract technical & domain skills, match with relevant jobs, analyze skill gaps, generate a personalized week-by-week learning roadmap, and chat with an AI career mentor.

---

## ✨ Key Features

- **📄 Multi-Format Resume Parsing:** Extracts and normalizes text from PDF, DOCX, and TXT resumes.
- **🧠 Career Domain Classification (DistilBERT):** Predicts the top-3 matching career categories with confidence scores using a fine-tuned `distilbert-base-uncased` classifier (`83.49%` accuracy).
- **🏷️ Automated Skill Extraction:** Identifies normalized technical, analytical, and business skills using boundary-aware pattern matching.
- **🎯 Semantic Job Matching & Skill Gap Analysis:** Matches resumes against 5,000 indexed job postings using `all-MiniLM-L6-v2` embeddings and cosine similarity, highlighting **Matched Skills**, **Missing Skills**, and **Skill Coverage (%)**.
- **🗺️ Personalized Career Roadmap (Gemini AI):** Generates a structured 4–12 week learning plan, portfolio project ideas, and interview checklist via `gemini-3.5-flash-lite` (with downloadable `.md` export and offline fallback).
- **💬 AI Career Assistant (RAG):** Interactive chat grounded in retrieved career guidance documents and the candidate's extracted profile.

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend UI** | Streamlit |
| **Classification Model** | PyTorch, Hugging Face `transformers` (Fine-tuned DistilBERT) |
| **Semantic Search & RAG** | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Generative AI** | Google GenAI SDK (`google-genai`, `gemini-3.5-flash-lite`) |
| **Document Parsing** | `pypdf`, `python-docx` |
| **Data & Serialization** | `pandas`, `numpy`, `scikit-learn`, `joblib` |

---

## 📁 Project Structure

```text
nextstep-ai/
├── app.py                      # Streamlit web application & UI
├── core.py                     # NLP, skill gap, RAG, and Gemini pipeline
├── requirements.txt            # Python dependencies
├── NextStepAI_Complete.ipynb   # End-to-end training & experimentation notebook
├── .streamlit/config.toml        # Streamlit UI theme
├── nextstep_distilbert_clf/    # Fine-tuned DistilBERT model & tokenizer (Git LFS)
├── label_encoder.joblib        # Saved category label encoder
├── jobs_pool.pkl               # Preprocessed job listings dataset (Git LFS)
└── job_embeddings.pt           # Precomputed job embeddings tensor (Git LFS)
```

---

## 🚀 Run Locally

1. **Clone the repository** (requires [Git LFS](https://git-lfs.com/) for model files):
   ```bash
   git lfs install
   git clone https://github.com/abhiramis05/nextstep-ai.git
   cd nextstep-ai
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your Gemini API key** *(optional — offline fallback works without it)*:
   ```bash
   # Windows PowerShell
   $env:GEMINI_API_KEY="your-gemini-api-key"
   ```

4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (with Git LFS enabled).
2. Open [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
3. Select repository `abhiramis05/nextstep-ai`, branch `main`, and main file `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ```
5. Click **Deploy**.
