"""Core NLP, recommendation, RAG, and roadmap logic for NextStep AI."""

from __future__ import annotations

import html
import io
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from docx import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForSequenceClassification, AutoTokenizer

GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"

SKILLS_DICTIONARY = list(
    dict.fromkeys(
        [
            # Programming & Web
            "python", "java", "javascript", "typescript", "c++", "php", "ruby", "c#",
            "scala", "kotlin", "swift", "go", "r programming",
            "html", "css", "bootstrap", "react", "angular", "angularjs", "node.js",
            "express.js", "jquery", "django", "flask", "spring", "spring boot",
            "asp.net", "rest api", "restful api",
            # Databases & Data Science
            "sql", "mysql", "postgresql", "mongodb", "oracle", "sqlite", "pl/sql",
            "plsql", "sql server", "sql loader", "database management",
            "data science", "data analysis", "data analytics", "data visualization",
            "data cleaning", "data wrangling", "data mining", "statistics",
            "business analytics", "exploratory data analysis", "predictive analytics",
            "machine learning", "deep learning", "natural language processing", "nlp",
            "generative ai", "artificial intelligence", "computer vision",
            "pandas", "numpy", "scipy", "matplotlib", "seaborn", "scikit-learn",
            "tensorflow", "pytorch", "keras", "opencv", "nltk", "spacy",
            # BI, Cloud, DevOps & Testing
            "excel", "advanced excel", "power bi", "tableau", "looker", "google analytics",
            "aws", "amazon web services", "azure", "google cloud", "gcp", "docker",
            "kubernetes", "jenkins", "git", "github", "gitlab", "linux", "unix",
            "software testing", "manual testing", "automation testing", "selenium",
            "junit", "testng", "unit testing", "integration testing", "quality assurance", "qa testing",
            # Java, Software Engineering & Finance
            "j2ee", "servlets", "jsp", "hibernate", "jdbc", "tomcat", "maven", "gradle",
            "data structures", "algorithms", "object oriented programming", "oops",
            "agile", "scrum", "software development", "application development", "debugging", "api development",
            "indirect taxation", "tax planning", "tax management", "tax compliance",
            "financial reporting", "accounting", "accounts payable", "accounts receivable", "auditing", "gst",
            "as400", "as/400", "jd edwards", "erp", "enterprise resource planning",
            # Operations, IT & Business
            "production management", "production planning", "production line management",
            "quality control", "equipment handling", "inventory management",
            "data center operations", "network administration", "system administration",
            "security monitoring", "it infrastructure", "it hardware",
            "data entry", "data processing", "customer service", "communication skills",
            "problem solving", "project management", "technical support", "business analysis",
            "typing", "ms office", "team management", "operations management",
            "process management", "project coordination", "marketing", "sales",
            "human resources", "hr", "recruitment", "talent acquisition", "payroll",
            "employee relations", "performance management", "teaching", "medical",
            "site engineering", "journalism", "design", "executive assistant", "strategy",
            "legal", "architecture", "export", "supply chain", "logistics",
            "customer relationship management",
        ]
    )
)

SKILL_PATTERNS = {
    skill: re.compile(r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])")
    for skill in SKILLS_DICTIONARY
}

CAREER_KNOWLEDGE_BASE = [
    {
        "topic": "ATS Resume Optimization",
        "content": (
            "Mirror exact skill keywords from the job description, use standard headings "
            "(Summary, Skills, Experience, Education, Projects), avoid complex tables, "
            "and quantify results using action verbs and numbers."
        ),
    },
    {
        "topic": "Fresh Graduate Portfolio Strategy",
        "content": (
            "Freshers without full-time experience should highlight 2 to 3 end-to-end projects "
            "with GitHub links, internships, and hackathons. State the problem, tools used, and measurable outcome."
        ),
    },
    {
        "topic": "Data Science & AI Career Path",
        "content": (
            "Entry-level Data Science and AI roles look for Python, SQL, Pandas, NumPy, Scikit-Learn, "
            "visualization (Matplotlib, Power BI, or Tableau), statistics, and at least one deployed ML or RAG project."
        ),
    },
    {
        "topic": "Software Engineering Interview Prep",
        "content": (
            "Software interviews test Data Structures and Algorithms, Object-Oriented Programming, "
            "SQL queries, REST APIs, Git workflows, and behavioral STAR-method answers."
        ),
    },
    {
        "topic": "HR, Finance & Business Roles",
        "content": (
            "For HR, Finance, Sales, and Business Analyst roles, employers value Excel, "
            "domain tools (payroll, GST, financial reporting, CRM), stakeholder communication, and problem-solving."
        ),
    },
    {
        "topic": "Closing Skill Gaps Effectively",
        "content": (
            "Prioritize core high-frequency missing skills first, spend 70% of time building mini-projects "
            "and 30% on theory, then add the finished projects directly onto your resume."
        ),
    },
]


def clean_text(text: str) -> str:
    """Normalize raw HTML, URLs, and whitespace while keeping readable text."""
    text = str(text)
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_for_clf(text: str) -> str:
    """Preprocess resume text to match DistilBERT training normalization."""
    text = str(text).lower()
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_text_from_bytes(file_name: str, file_bytes: bytes) -> str:
    """Extract and clean text from an uploaded PDF, DOCX, or TXT file."""
    ext = Path(file_name).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        doc = Document(io.BytesIO(file_bytes))
        raw = "\n".join(p.text for p in doc.paragraphs)
    elif ext == ".txt":
        raw = file_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {ext}. Please upload PDF, DOCX, or TXT.")
    return clean_text(raw)


def extract_skills(text: str) -> list[str]:
    """Extract normalized skills using boundary-aware regex matching."""
    lowered = str(text).lower()
    return [skill for skill, pattern in SKILL_PATTERNS.items() if pattern.search(lowered)]


def analyze_skill_gap(candidate_skills: list[str], required_skills: list[str]) -> dict[str, Any]:
    """Compute matched, missing, additional skills and skill coverage percentage."""
    candidate_set = set(candidate_skills)
    required_set = set(required_skills)

    matched = sorted(candidate_set.intersection(required_set))
    missing = sorted(required_set.difference(candidate_set))
    additional = sorted(candidate_set.difference(required_set))
    match_pct = (len(matched) / len(required_set) * 100.0) if required_set else 0.0

    return {
        "Matched Skills": matched,
        "Missing Skills": missing,
        "Additional Skills": additional,
        "Match Percentage": round(match_pct, 2),
    }


def _resolve_artifact_root(base: Path) -> Path:
    """Return base or nested nextstep_ai_app/ subfolder if artifacts live there."""
    if (base / "nextstep_distilbert_clf").exists():
        return base
    nested = base / "nextstep_ai_app"
    if (nested / "nextstep_distilbert_clf").exists():
        return nested
    return base


def _download_artifacts_from_gdrive(base: Path, gdrive_url: str) -> None:
    """Download exported model & job artifacts from a shared Google Drive folder or zip."""
    import gdown

    base.mkdir(parents=True, exist_ok=True)
    url = gdrive_url.strip()
    if "/folders/" in url:
        gdown.download_folder(url=url, output=str(base), quiet=False, use_cookies=False)
        return

    zip_path = base / "nextstep_ai_app.zip"
    gdown.download(url=url, output=str(zip_path), quiet=False, fuzzy=True)
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base)
        zip_path.unlink(missing_ok=True)


def load_artifacts(artifacts_dir: str | Path, gdrive_url: str | None = None) -> dict[str, Any]:
    """Load DistilBERT classifier, label encoder, job pool, and SentenceTransformer embeddings."""
    base = _resolve_artifact_root(Path(artifacts_dir))
    clf_dir = base / "nextstep_distilbert_clf"
    le_path = base / "label_encoder.joblib"
    jobs_pkl_path = base / "jobs_pool.pkl"
    jobs_emb_pt_path = base / "job_embeddings.pt"
    jobs_emb_npy_path = base / "job_embeddings.npy"

    has_all = (
        clf_dir.exists()
        and le_path.exists()
        and jobs_pkl_path.exists()
        and (jobs_emb_pt_path.exists() or jobs_emb_npy_path.exists())
    )
    remote_url = (gdrive_url or os.environ.get("MODEL_GDRIVE_URL") or "").strip()
    if not has_all and remote_url:
        _download_artifacts_from_gdrive(Path(artifacts_dir), remote_url)
        base = _resolve_artifact_root(Path(artifacts_dir))
        clf_dir = base / "nextstep_distilbert_clf"
        le_path = base / "label_encoder.joblib"
        jobs_pkl_path = base / "jobs_pool.pkl"
        jobs_emb_pt_path = base / "job_embeddings.pt"
        jobs_emb_npy_path = base / "job_embeddings.npy"

    missing = [
        str(p.name)
        for p in (clf_dir, le_path, jobs_pkl_path)
        if not p.exists()
    ]
    if not jobs_emb_pt_path.exists() and not jobs_emb_npy_path.exists():
        missing.append("job_embeddings.pt (or job_embeddings.npy)")
    if missing:
        raise FileNotFoundError(
            "Missing exported model/data files in "
            f"'{base.resolve()}': {', '.join(missing)}. "
            "Provide MODEL_GDRIVE_URL or run the Colab export cell first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(str(clf_dir))
    dl_model = AutoModelForSequenceClassification.from_pretrained(str(clf_dir)).to(device)
    dl_model.eval()

    label_encoder = joblib.load(le_path)
    jobs_pool = pd.read_pickle(jobs_pkl_path).reset_index(drop=True)

    if jobs_emb_pt_path.exists():
        job_embeddings = torch.load(jobs_emb_pt_path, map_location=device)
    else:
        job_embeddings = torch.tensor(np.load(jobs_emb_npy_path), dtype=torch.float32, device=device)

    embed_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    kb_texts = [f"{doc['topic']}: {doc['content']}" for doc in CAREER_KNOWLEDGE_BASE]
    kb_embeddings = embed_model.encode(kb_texts, convert_to_tensor=True, normalize_embeddings=True)

    return {
        "tokenizer": tokenizer,
        "dl_model": dl_model,
        "label_encoder": label_encoder,
        "jobs_pool": jobs_pool,
        "job_embeddings": job_embeddings,
        "embed_model": embed_model,
        "kb_embeddings": kb_embeddings,
        "device": device,
    }


def predict_resume_category(
    resume_text: str,
    tokenizer: Any,
    dl_model: Any,
    label_encoder: Any,
    top_k: int = 3,
) -> tuple[str, list[tuple[str, float]]]:
    """Predict top-k resume categories and confidence scores using fine-tuned DistilBERT."""
    cleaned = clean_for_clf(resume_text)
    inputs = tokenizer(
        cleaned,
        truncation=True,
        padding=True,
        max_length=384,
        return_tensors="pt",
    )
    device = next(dl_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = dl_model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0]

    k = min(top_k, len(probs))
    top_probs, top_ids = torch.topk(probs, k=k)
    top_predictions = [
        (str(label_encoder.inverse_transform([idx.item()])[0]), round(prob.item() * 100, 2))
        for prob, idx in zip(top_probs, top_ids)
    ]
    return top_predictions[0][0], top_predictions


def recommend_with_skill_gap(
    resume_text: str,
    embed_model: SentenceTransformer,
    jobs_pool: pd.DataFrame,
    job_embeddings: torch.Tensor,
    top_n: int = 5,
) -> tuple[list[str], pd.DataFrame]:
    """Recommend top-N semantic job matches and compute per-job skill gaps."""
    candidate_skills = extract_skills(resume_text)
    resume_emb = embed_model.encode(resume_text, convert_to_tensor=True, normalize_embeddings=True)
    scores = util.cos_sim(resume_emb, job_embeddings.to(resume_emb.device))[0]
    top_results = scores.topk(min(top_n, len(jobs_pool)))

    rows: list[dict[str, Any]] = []
    for score, idx in zip(top_results.values, top_results.indices):
        job_idx = idx.item()
        job = jobs_pool.iloc[job_idx]
        req_skills = job.get("extracted_skills", [])
        if not isinstance(req_skills, list):
            req_skills = extract_skills(str(job.get("job_text", "")))
        gap = analyze_skill_gap(candidate_skills, req_skills)
        rows.append(
            {
                "Job Index": job_idx,
                "Job Title": str(job.get("jobtitle", "Untitled Role")).title(),
                "Company": str(job.get("company", "Not Specified")).title(),
                "Location": str(job.get("joblocation_address", "Not Specified")).title(),
                "Experience": str(job.get("experience", "Not Specified")),
                "Required Skills": req_skills,
                "Match Score (%)": round(score.item() * 100, 2),
                "Skill Coverage (%)": gap["Match Percentage"],
                "Matched Skills": gap["Matched Skills"],
                "Missing Skills": gap["Missing Skills"],
            }
        )

    return candidate_skills, pd.DataFrame(rows)


def retrieve_career_context(
    query: str,
    embed_model: SentenceTransformer,
    kb_embeddings: torch.Tensor,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve top-k relevant career guidance snippets from the knowledge base."""
    q_emb = embed_model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    scores = util.cos_sim(q_emb, kb_embeddings.to(q_emb.device))[0]
    top_res = scores.topk(min(top_k, len(CAREER_KNOWLEDGE_BASE)))

    return [
        {
            "topic": CAREER_KNOWLEDGE_BASE[idx.item()]["topic"],
            "content": CAREER_KNOWLEDGE_BASE[idx.item()]["content"],
            "score": round(score.item(), 3),
        }
        for score, idx in zip(top_res.values, top_res.indices)
    ]


def build_gemini_client(api_key: str | None) -> Any:
    """Create a Google GenAI client if an API key is provided."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return None
    from google import genai

    return genai.Client(api_key=key)


def generate_career_roadmap(
    gemini_client: Any,
    target_role: str,
    candidate_skills: list[str],
    matched_skills: list[str],
    missing_skills: list[str],
    weeks: int = 8,
) -> tuple[str, str | None]:
    """Generate a personalized career roadmap via Gemini, falling back offline on error."""
    fallback = "\n".join(
        [
            f"### {target_role} — {weeks}-Week Offline Roadmap",
            f"- **Strengths (Matched Skills):** {', '.join(matched_skills) if matched_skills else 'Core domain skills'}",
            f"- **Priority Skills to Learn:** {', '.join(missing_skills) if missing_skills else 'Advanced role tools'}",
            "- **Phase 1 (Early Weeks):** Master top missing fundamentals with daily hands-on exercises.",
            "- **Phase 2 (Mid Weeks):** Build 2 portfolio projects combining matched and newly learned skills.",
            "- **Phase 3 (Final Weeks):** Tailor resume keywords for ATS and practice technical + STAR interviews.",
        ]
    )
    if gemini_client is None:
        return fallback, "No Gemini API key configured — showing offline roadmap."

    prompt = f"""Create a practical {weeks}-week personalized career roadmap.

Target Job Role: {target_role}
Existing Skills: {', '.join(candidate_skills) if candidate_skills else 'General background'}
Matched Skills: {', '.join(matched_skills) if matched_skills else 'None'}
Missing Skills: {', '.join(missing_skills) if missing_skills else 'None'}

Format clearly in Markdown with:
1. Priority order for missing skills
2. Week-by-week plan (4 phases across {weeks} weeks)
3. 2 portfolio project ideas
4. Interview preparation checklist"""

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )
        return response.text or fallback, None
    except Exception as exc:  # noqa: BLE001 - show graceful offline fallback in UI
        return fallback, f"Gemini API fallback triggered: {exc}"


def career_assistant_rag(
    gemini_client: Any,
    embed_model: SentenceTransformer,
    kb_embeddings: torch.Tensor,
    question: str,
    predicted_category: str | None = None,
    candidate_skills: list[str] | None = None,
    target_job: str | None = None,
    missing_skills: list[str] | None = None,
) -> dict[str, Any]:
    """Answer user career questions grounded in RAG context and resume analysis."""
    retrieved_docs = retrieve_career_context(question, embed_model, kb_embeddings, top_k=3)
    context_block = "\n".join(
        [f"- [{d['topic']}]: {d['content']}" for d in retrieved_docs]
    )
    profile_block = (
        f"Predicted Resume Category: {predicted_category or 'Not provided'}\n"
        f"Extracted Candidate Skills: {', '.join(candidate_skills or []) or 'None detected'}\n"
        f"Target Job Role: {target_job or 'Not selected'}\n"
        f"Missing Skills: {', '.join(missing_skills or []) or 'None'}"
    )

    fallback_answer = (
        "**[Offline RAG Fallback]**\n\nRelevant Guidance:\n" + context_block
    )
    if gemini_client is None:
        return {
            "answer": fallback_answer,
            "sources": retrieved_docs,
            "warning": "No Gemini API key configured — showing offline RAG guidance.",
        }

    prompt = f"""You are NextStep AI, a helpful career mentor for fresh graduates and job seekers.
Use the retrieved knowledge base context and the candidate profile below to give practical, specific advice.

=== RETRIEVED KNOWLEDGE BASE (RAG) ===
{context_block}

=== CANDIDATE PROFILE ===
{profile_block}

=== USER QUESTION ===
{question}

Provide a clear, actionable answer grounded in the candidate's skills and gaps."""

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
        )
        return {
            "answer": response.text or fallback_answer,
            "sources": retrieved_docs,
            "warning": None,
        }
    except Exception as exc:  # noqa: BLE001 - show graceful offline fallback in UI
        return {
            "answer": fallback_answer,
            "sources": retrieved_docs,
            "warning": f"Gemini API fallback triggered: {exc}",
        }
