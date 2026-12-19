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

CATEGORY_DESCRIPTIONS = {
    "ACCOUNTANT": "accounting, auditing, bookkeeping, taxation, GST, accounts payable, accounts receivable, balance sheet, ledger, CPA, Tally, financial statements",
    "ADVOCATE": "law, legal counsel, litigation, attorney, court, contracts, compliance, jurisprudence, legal research, corporate law, advocate",
    "AGRICULTURE": "agriculture, farming, agronomy, crop science, soil, irrigation, livestock, dairy, horticulture, harvesting, fertilizer, pesticide, rural development",
    "APPAREL": "fashion, apparel, garment, textile, merchandising, tailoring, clothing production, pattern making, sewing, retail fashion, fabric",
    "ARTS": "fine arts, painting, sculpture, drawing, theater, acting, music, dance, museum, art gallery, performing arts, visual arts, creative writing, art history",
    "AUTOMOBILE": "automobile, automotive engineering, vehicles, cars, engines, diagnostics, dealership, auto repair, mechanic, powertrain, transmission",
    "AVIATION": "aviation, aircraft, pilot, aerospace, flight operations, airline, airport, air traffic, avionics, cabin crew, aircraft maintenance",
    "BANKING": "banking, retail banking, credit risk, loans, mortgages, underwriting, KYC, branch operations, treasury, commercial banking, financial institution",
    "BPO": "business process outsourcing, call center, voice process, customer support, telecalling, back office, helpdesk, KPO, SLA, client escalation",
    "BUSINESS-DEVELOPMENT": "business development, lead generation, partnerships, B2B sales, client acquisition, revenue growth, proposals, market expansion, key accounts",
    "CHEF": "chef, culinary, cooking, kitchen management, menu planning, food preparation, baking, pastry, food safety, restaurant, catering, hospitality",
    "CONSTRUCTION": "construction, civil site, contractor, structural building, concrete, surveying, project site, OSHA safety, estimation, heavy equipment, masonry",
    "CONSULTANT": "consulting, management consulting, advisory, strategy, process improvement, client engagements, business transformation, stakeholder workshops",
    "DESIGNER": "graphic design, UI UX design, interior design, industrial design, Figma, Photoshop, Illustrator, branding, typography, layout, visual communication",
    "DIGITAL-MEDIA": "digital media, social media, SEO, SEM, content creation, video editing, digital marketing, YouTube, podcast, web analytics, online campaigns",
    "ENGINEERING": "mechanical engineering, electrical engineering, electronics, civil engineering, chemical engineering, CAD, SolidWorks, manufacturing, embedded systems, HVAC",
    "FINANCE": "corporate finance, financial analysis, investment banking, budgeting, forecasting, valuation, portfolio management, risk management, equity research, CFO",
    "FITNESS": "fitness, personal trainer, gym, strength training, nutrition, wellness, yoga, athletic coaching, exercise physiology, kinesiology, sports",
    "HEALTHCARE": "healthcare, medical, nursing, hospital, clinical, patient care, pharmacy, doctor, physician, diagnosis, EMR, public health, therapy",
    "HR": "human resources, recruitment, talent acquisition, onboarding, payroll, employee relations, performance management, HRIS, compensation, benefits, training",
    "INFORMATION-TECHNOLOGY": "information technology, software engineering, software development, programming, Java, Python, JavaScript, HTML, CSS, Flask, Django, React, SQL, MySQL, PostgreSQL, databases, web development, REST API, Git, GitHub, cloud, AWS, Docker, DevOps, machine learning, deep learning, AI, NLP, data science, data analyst, data analysis, data analytics, data visualization, data cleaning, exploratory data analysis, business intelligence, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn, Power BI, Tableau, Excel dashboards, software testing, manual testing, automation testing, Selenium, TestNG, QA, cybersecurity, networking, system administration",
    "PUBLIC-RELATIONS": "public relations, media relations, press releases, corporate communications, crisis communications, brand reputation, event publicity, spokesperson",
    "SALES": "sales, retail sales, account executive, territory sales, closing deals, quota, CRM, Salesforce, pipeline management, negotiation, merchandising",
    "TEACHER": "school teacher, classroom instruction, curriculum design, lesson planning, lecturing, professor, tutoring, pedagogy, academic grading, syllabus, student mentoring, primary education, secondary education",
}


def normalize_extracted_text(text: str) -> str:
    """Fix common PDF ligature and hyphenation artifacts before general cleaning."""
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\u00ad", "")
    text = re.sub(r"([a-zA-Z])-\s*\n\s*([a-zA-Z])", r"\1\2", text)
    return text


def clean_text(text: str) -> str:
    """Normalize raw HTML, URLs, and whitespace while keeping readable text."""
    text = str(text)
    text = html.unescape(text)
    text = normalize_extracted_text(text)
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
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        raw = "\n".join(parts)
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
        try:
            job_embeddings = torch.load(jobs_emb_pt_path, map_location=device, weights_only=True)
        except TypeError:
            job_embeddings = torch.load(jobs_emb_pt_path, map_location=device)
    else:
        job_embeddings = torch.tensor(np.load(jobs_emb_npy_path), dtype=torch.float32, device=device)

    embed_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    kb_texts = [f"{doc['topic']}: {doc['content']}" for doc in CAREER_KNOWLEDGE_BASE]
    kb_embeddings = embed_model.encode(kb_texts, convert_to_tensor=True, normalize_embeddings=True)

    category_labels = [str(c) for c in label_encoder.classes_]
    category_texts = [
        f"{label.replace('-', ' ')}: {CATEGORY_DESCRIPTIONS.get(label.upper(), label.replace('-', ' '))}"
        for label in category_labels
    ]
    category_embeddings = embed_model.encode(
        category_texts, convert_to_tensor=True, normalize_embeddings=True
    )

    return {
        "tokenizer": tokenizer,
        "dl_model": dl_model,
        "label_encoder": label_encoder,
        "jobs_pool": jobs_pool,
        "job_embeddings": job_embeddings,
        "embed_model": embed_model,
        "kb_embeddings": kb_embeddings,
        "category_embeddings": category_embeddings,
        "device": device,
    }


def predict_resume_category_detailed(
    resume_text: str,
    tokenizer: Any,
    dl_model: Any,
    label_encoder: Any,
    top_k: int = 3,
    embed_model: SentenceTransformer | None = None,
    category_embeddings: torch.Tensor | None = None,
    candidate_skills: list[str] | None = None,
    semantic_temp: float = 0.06,
) -> dict[str, Any]:
    """Predict top-k resume categories using confidence-gated DistilBERT + semantic prototypes.

    When DistilBERT is confident (high top-1 probability and clear margin over top-2),
    DistilBERT dominates. When DistilBERT is uncertain on out-of-distribution resumes
    (e.g., shorter or modern PDFs where probabilities flatten out), semantic similarity
    against all 24 domain prototypes stabilizes the prediction.
    """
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
        bert_probs = torch.softmax(logits, dim=1)[0].detach().cpu()

    k = min(top_k, len(bert_probs))
    raw_top_probs, raw_top_ids = torch.topk(bert_probs, k=k)
    raw_top_predictions = [
        (str(label_encoder.inverse_transform([idx.item()])[0]), round(prob.item() * 100, 2))
        for prob, idx in zip(raw_top_probs, raw_top_ids)
    ]

    top1_prob = raw_top_probs[0].item()
    top2_prob = raw_top_probs[1].item() if len(raw_top_probs) > 1 else 0.0
    margin = top1_prob - top2_prob

    if top1_prob >= 0.70 and margin >= 0.35:
        confidence_level = "High"
        bert_weight = 0.80
    elif top1_prob < 0.45 or margin < 0.20:
        confidence_level = "Low"
        bert_weight = 0.15
    else:
        confidence_level = "Moderate"
        bert_weight = 0.40

    used_hybrid = embed_model is not None and category_embeddings is not None
    if used_hybrid:
        skills_list = candidate_skills if candidate_skills is not None else extract_skills(resume_text)
        query_text = resume_text
        if skills_list:
            query_text = f"{resume_text}\nSkills: {', '.join(skills_list)}"
        resume_emb = embed_model.encode(query_text, convert_to_tensor=True, normalize_embeddings=True)
        sim_scores = util.cos_sim(resume_emb, category_embeddings.to(resume_emb.device))[0].detach().cpu()
        sem_probs = torch.softmax(sim_scores / semantic_temp, dim=0)

        final_probs = bert_weight * bert_probs + (1.0 - bert_weight) * sem_probs
        sem_top_probs, sem_top_ids = torch.topk(sem_probs, k=k)
        semantic_top_predictions = [
            (str(label_encoder.inverse_transform([idx.item()])[0]), round(prob.item() * 100, 2))
            for prob, idx in zip(sem_top_probs, sem_top_ids)
        ]
    else:
        bert_weight = 1.0
        final_probs = bert_probs
        semantic_top_predictions = []

    top_probs, top_ids = torch.topk(final_probs, k=k)
    top_predictions = [
        (str(label_encoder.inverse_transform([idx.item()])[0]), round(prob.item() * 100, 2))
        for prob, idx in zip(top_probs, top_ids)
    ]

    return {
        "pred_category": top_predictions[0][0],
        "top_predictions": top_predictions,
        "raw_distilbert_top": raw_top_predictions,
        "semantic_top": semantic_top_predictions,
        "confidence_level": confidence_level,
        "bert_weight": round(bert_weight, 2),
        "used_hybrid": used_hybrid,
    }


def predict_resume_category(
    resume_text: str,
    tokenizer: Any,
    dl_model: Any,
    label_encoder: Any,
    top_k: int = 3,
    embed_model: SentenceTransformer | None = None,
    category_embeddings: torch.Tensor | None = None,
    candidate_skills: list[str] | None = None,
) -> tuple[str, list[tuple[str, float]]]:
    """Predict top-k resume categories and confidence scores."""
    result = predict_resume_category_detailed(
        resume_text=resume_text,
        tokenizer=tokenizer,
        dl_model=dl_model,
        label_encoder=label_encoder,
        top_k=top_k,
        embed_model=embed_model,
        category_embeddings=category_embeddings,
        candidate_skills=candidate_skills,
    )
    return result["pred_category"], result["top_predictions"]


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


def build_analysis_report_md(
    pred_category: str,
    top3_preds: list[tuple[str, float]],
    candidate_skills: list[str],
    recs_df: pd.DataFrame,
    pred_details: dict[str, Any] | None = None,
    roadmap_md: str = "",
) -> str:
    """Build a downloadable Markdown summary of the full NextStep AI career analysis."""
    lines = [
        "# NextStep AI — Career Intelligence Report",
        "",
        "## 1. Career Domain Classification",
        f"- **Predicted Category:** {pred_category.title()}",
    ]
    if pred_details and pred_details.get("used_hybrid"):
        bert_pct = int(round(pred_details["bert_weight"] * 100))
        sem_pct = 100 - bert_pct
        lines.append(
            f"- **Classifier Confidence:** {pred_details['confidence_level']} "
            f"({bert_pct}% DistilBERT / {sem_pct}% Semantic Domain Match)"
        )
    lines.append(
        "- **Top-3 Final Predictions:** "
        + ", ".join(f"{name.title()} ({score:.2f}%)" for name, score in top3_preds)
    )
    if pred_details and pred_details.get("raw_distilbert_top"):
        lines.append(
            "- **Raw DistilBERT Top-3:** "
            + ", ".join(f"{name.title()} ({score:.2f}%)" for name, score in pred_details["raw_distilbert_top"])
        )
    if pred_details and pred_details.get("semantic_top"):
        lines.append(
            "- **Semantic Domain Top-3:** "
            + ", ".join(f"{name.title()} ({score:.2f}%)" for name, score in pred_details["semantic_top"])
        )

    lines.extend(
        [
            "",
            "## 2. Extracted Skills",
            ", ".join(candidate_skills) if candidate_skills else "None detected",
            "",
            "## 3. Top Recommended Jobs & Skill Gaps",
        ]
    )

    for idx, row in recs_df.iterrows():
        matched = ", ".join(row["Matched Skills"]) if row["Matched Skills"] else "None"
        missing = ", ".join(row["Missing Skills"]) if row["Missing Skills"] else "None"
        lines.extend(
            [
                "",
                f"### #{idx + 1} — {row['Job Title']} ({row['Company']})",
                f"- **Location:** {row['Location']} | **Experience:** {row['Experience']}",
                f"- **Semantic Match Score:** {row['Match Score (%)']:.2f}% | **Skill Coverage:** {row['Skill Coverage (%)']:.2f}%",
                f"- **Matched Skills:** {matched}",
                f"- **Missing Skills:** {missing}",
            ]
        )

    if roadmap_md.strip():
        lines.extend(["", "## 4. Personalized Career Roadmap", "", roadmap_md.strip()])

    lines.append("")
    return "\n".join(lines)
