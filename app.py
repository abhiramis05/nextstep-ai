"""Polished Streamlit web interface for NextStep AI."""

from __future__ import annotations

import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from core import (
    build_analysis_report_md,
    build_gemini_client,
    career_assistant_rag,
    extract_text_from_bytes,
    generate_career_roadmap,
    load_artifacts,
    predict_resume_category_detailed,
    recommend_with_skill_gap,
)

SAMPLE_RESUME = """Aarav Sharma — Aspiring Data Scientist & ML Engineer
Summary: Final-year B.Tech Computer Science graduate with hands-on experience in Python, SQL, Pandas, NumPy, Scikit-Learn, and NLP. Built end-to-end machine learning and RAG applications with Streamlit and Git.
Skills: Python, SQL, MySQL, Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn, NLP, Machine Learning, Deep Learning, Git, GitHub, REST API, Docker, Tableau.
Projects:
1. Customer Churn Prediction using Scikit-Learn and XGBoost with interactive Tableau dashboard.
2. Resume Screening & Career Recommendation Engine using DistilBERT and Sentence Transformers."""

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0b1220 0%, #172554 52%, #0369a1 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        padding: 2rem 2.3rem;
        border-radius: 20px;
        color: #f8fafc;
        margin-bottom: 1.4rem;
        box-shadow: 0 18px 40px rgba(2, 6, 23, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(125, 211, 252, 0.38);
        color: #bae6fd;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        font-size: 2.35rem;
        font-weight: 800;
        margin: 0 0 0.45rem 0;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: rgba(241, 245, 249, 0.88);
        margin: 0;
        max-width: 780px;
        line-height: 1.5;
    }
    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-top: 3px solid #38bdf8;
        border-radius: 16px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 8px 22px rgba(2, 6, 23, 0.22);
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: rgba(203, 213, 225, 0.78);
        margin-bottom: 0.3rem;
        font-weight: 700;
    }
    .kpi-value {
        font-size: 1.32rem;
        font-weight: 800;
        line-height: 1.25;
        color: #f8fafc;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: rgba(148, 163, 184, 0.9);
        margin-top: 0.2rem;
    }
    .panel-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 16px;
        padding: 1.2rem 1.35rem;
        margin-bottom: 1rem;
    }
    .skill-pill {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.3rem 0.2rem 0;
    }
    .pill-blue {
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.36);
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.14);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.38);
    }
    .pill-amber {
        background: rgba(245, 158, 11, 0.14);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.38);
    }
    .pill-slate {
        background: rgba(148, 163, 184, 0.15);
        color: #e2e8f0;
        border: 1px solid rgba(148, 163, 184, 0.35);
    }
    .job-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.7), rgba(15, 23, 42, 0.7));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-left: 4px solid #0ea5e9;
        border-radius: 15px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.65rem;
    }
    .job-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-bottom: 0.25rem;
    }
    .job-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .job-meta {
        font-size: 0.89rem;
        color: rgba(203, 213, 225, 0.82);
    }
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.03em;
    }
    .badge-high {
        background: rgba(16, 185, 129, 0.18);
        color: #6ee7b7;
        border: 1px solid rgba(16, 185, 129, 0.42);
    }
    .badge-mid {
        background: rgba(56, 189, 248, 0.18);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.42);
    }
    .badge-low {
        background: rgba(245, 158, 11, 0.18);
        color: #fcd34d;
        border: 1px solid rgba(245, 158, 11, 0.42);
    }
    .section-divider {
        margin: 0.5rem 0 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.55rem 1.05rem;
        font-weight: 600;
    }
</style>
"""


def get_setting(key: str) -> str:
    """Safely read a config setting from Streamlit secrets or environment variables."""
    try:
        secret_val = st.secrets.get(key, "")
        if secret_val:
            return str(secret_val).strip()
    except Exception:
        pass
    return os.environ.get(key, "").strip()


@st.cache_resource(show_spinner="Loading NextStep AI models and job index...")
def cached_load_artifacts(artifacts_dir: str, gdrive_url: str):
    return load_artifacts(artifacts_dir, gdrive_url=gdrive_url)


def render_skill_pills(skills: list[str], variant: str = "blue", empty_msg: str = "None") -> str:
    """Render a list of skills as styled HTML pill badges."""
    if not skills:
        return f"<span style='opacity:0.7;font-size:0.9rem;'>{html.escape(empty_msg)}</span>"
    cls = {
        "blue": "pill-blue",
        "green": "pill-green",
        "amber": "pill-amber",
        "slate": "pill-slate",
    }.get(variant, "pill-blue")
    return "".join(
        f"<span class='skill-pill {cls}'>{html.escape(str(skill))}</span>"
        for skill in skills
    )


def render_kpi_card(label: str, value: str, subtext: str = "", accent: str = "#38bdf8") -> None:
    sub_html = f"<div class='kpi-sub'>{html.escape(subtext)}</div>" if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def match_tier_badge(score_pct: float) -> tuple[str, str]:
    """Return label and CSS class for a semantic job match percentage."""
    if score_pct >= 65:
        return "Strong Match", "badge-high"
    if score_pct >= 50:
        return "Good Match", "badge-mid"
    return "Partial Match", "badge-low"


def confidence_badge_html(level: str) -> str:
    """Return an HTML status pill describing DistilBERT prediction confidence."""
    if level == "High":
        return "<span class='status-badge badge-high'>High DistilBERT Confidence</span>"
    if level == "Moderate":
        return "<span class='status-badge badge-mid'>Moderate Confidence &bull; Hybrid Balanced</span>"
    return "<span class='status-badge badge-low'>Low BERT Confidence &bull; Semantic Refined</span>"


def init_session_state() -> None:
    defaults = {
        "resume_text": "",
        "pasted_text": "",
        "analysis": None,
        "roadmap_md": "",
        "roadmap_note": None,
        "roadmap_role": "",
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    st.set_page_config(
        page_title="NextStep AI — Career Intelligence",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-badge">AI CAREER INTELLIGENCE &bull; HYBRID DISTILBERT + RAG + GEMINI</div>
            <div class="hero-title">NextStep AI</div>
            <p class="hero-subtitle">
                Upload your resume to classify your career domain with confidence-gated hybrid NLP,
                discover semantic job matches, pinpoint skill gaps, generate a personalized roadmap,
                and chat with your AI career mentor.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Settings")
        top_n_jobs = st.slider("Top Job Recommendations", min_value=3, max_value=15, value=5)
        roadmap_weeks = st.slider("Roadmap Duration (Weeks)", min_value=4, max_value=12, value=8, step=2)

        server_gemini_key = get_setting("GEMINI_API_KEY")
        user_gemini_key = ""
        if server_gemini_key:
            st.success("Gemini AI: **Active**")
        else:
            st.info("Gemini AI: **Offline fallback** *(add `GEMINI_API_KEY` in Secrets to enable)*")

        with st.expander("Advanced Model Settings"):
            if not server_gemini_key:
                user_gemini_key = st.text_input(
                    "Gemini API Key (optional)",
                    value="",
                    type="password",
                    help="Used only for this session if no server key is set in Streamlit Secrets.",
                )
            default_dir = os.environ.get("NEXTSTEP_ARTIFACTS_DIR", str(Path(__file__).resolve().parent))
            artifacts_dir = st.text_input(
                "Model & Data Folder",
                value=default_dir,
                help="Folder containing nextstep_distilbert_clf/, label_encoder.joblib, jobs_pool.pkl, and job_embeddings.pt",
            )
            gdrive_url_input = st.text_input(
                "Google Drive Model Link (optional)",
                value=get_setting("MODEL_GDRIVE_URL"),
                help="Shared Google Drive folder or zip link if model files are not local.",
            )

        api_key_input = server_gemini_key or user_gemini_key.strip()

        st.divider()
        try:
            artifacts = cached_load_artifacts(artifacts_dir, gdrive_url_input)
            st.success(
                f"Models ready on **{artifacts['device'].upper()}**  \n"
                f"**{len(artifacts['jobs_pool']):,}** jobs indexed &bull; **24** career domains"
            )
        except Exception as err:  # noqa: BLE001
            st.error("Model files not found yet.")
            st.caption(str(err))
            artifacts = None

        st.caption(
            "Powered by fine-tuned **DistilBERT**, **all-MiniLM-L6-v2** semantic search, "
            "and **Google Gemini**."
        )

    if artifacts is None:
        st.warning(
            "Export your trained model and job embeddings from Colab first, "
            "or point **Model & Data Folder** under **Advanced Model Settings** to the folder containing them."
        )
        st.stop()

    gemini_client = build_gemini_client(api_key_input)

    st.subheader("1. Provide Your Resume")
    tab_upload, tab_paste = st.tabs(["Upload Resume File", "Paste Resume Text"])

    uploaded_text = ""
    with tab_upload:
        uploaded = st.file_uploader(
            "Choose a PDF, DOCX, or TXT resume",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            try:
                uploaded_text = extract_text_from_bytes(uploaded.name, uploaded.getvalue())
                if len(uploaded_text) < 50:
                    st.warning(
                        f"Loaded **{uploaded.name}**, but only {len(uploaded_text)} characters were extracted. "
                        "If this is a scanned/image PDF, paste your resume text in the **Paste Resume Text** tab."
                    )
                else:
                    st.success(f"Loaded **{uploaded.name}** ({len(uploaded_text):,} characters extracted).")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read file: {exc}")

    with tab_paste:
        col_sample, col_clear, _ = st.columns([1.3, 0.9, 2.8])
        with col_sample:
            if st.button("Load Sample Resume", use_container_width=True):
                st.session_state["pasted_text"] = SAMPLE_RESUME
        with col_clear:
            if st.button("Clear Text", use_container_width=True):
                st.session_state["pasted_text"] = ""
        pasted = st.text_area(
            "Paste your resume text here",
            key="pasted_text",
            height=180,
            placeholder="Paste resume summary, skills, projects, and experience...",
        )
        pasted_text = pasted.strip()

    if uploaded_text and pasted_text:
        input_source = st.radio(
            "Both a file and pasted text are provided — choose which to analyze:",
            options=["Uploaded file", "Pasted text"],
            horizontal=True,
        )
        candidate_input_text = uploaded_text if input_source == "Uploaded file" else pasted_text
    else:
        candidate_input_text = uploaded_text or pasted_text

    analyze_clicked = st.button("Analyze My Career Fit", type="primary", use_container_width=True)

    if analyze_clicked:
        active_text = candidate_input_text.strip() or st.session_state["resume_text"].strip()
        if not active_text:
            st.warning("Please upload a resume file or paste resume text first.")
        else:
            with st.spinner("Running hybrid DistilBERT + semantic classifier, skill extractor, and job matcher..."):
                skills, recs_df = recommend_with_skill_gap(
                    active_text,
                    artifacts["embed_model"],
                    artifacts["jobs_pool"],
                    artifacts["job_embeddings"],
                    top_n=top_n_jobs,
                )
                pred_details = predict_resume_category_detailed(
                    active_text,
                    artifacts["tokenizer"],
                    artifacts["dl_model"],
                    artifacts["label_encoder"],
                    top_k=3,
                    embed_model=artifacts["embed_model"],
                    category_embeddings=artifacts.get("category_embeddings"),
                    candidate_skills=skills,
                )
                st.session_state["resume_text"] = active_text
                st.session_state["analysis"] = {
                    "pred_category": pred_details["pred_category"],
                    "top3_preds": pred_details["top_predictions"],
                    "pred_details": pred_details,
                    "skills": skills,
                    "recs_df": recs_df,
                }
                st.session_state["roadmap_md"] = ""
                st.session_state["roadmap_note"] = None
                st.session_state["chat_history"] = []

    analysis = st.session_state["analysis"]
    if analysis is None:
        st.info("Upload or paste your resume above and click **Analyze My Career Fit** to view insights.")
        return

    pred_category: str = analysis["pred_category"]
    top3_preds: list[tuple[str, float]] = analysis["top3_preds"]
    pred_details: dict | None = analysis.get("pred_details")
    candidate_skills: list[str] = analysis["skills"]
    recs_df: pd.DataFrame = analysis["recs_df"]
    best_job = recs_df.iloc[0]

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    conf_sub = (
        f"{pred_details['confidence_level']} BERT confidence"
        if pred_details and pred_details.get("used_hybrid")
        else "DistilBERT prediction"
    )
    with k1:
        render_kpi_card("Predicted Domain", pred_category.title(), conf_sub, "#38bdf8")
    with k2:
        render_kpi_card(
            "Hybrid Score",
            f"{top3_preds[0][1]:.1f}%",
            f"Runner-up: {top3_preds[1][0].title()} ({top3_preds[1][1]:.1f}%)" if len(top3_preds) > 1 else "",
            "#818cf8",
        )
    with k3:
        render_kpi_card("Skills Detected", str(len(candidate_skills)), "Across technical & domain tags", "#10b981")
    with k4:
        render_kpi_card("Top Job Match", f"{best_job['Match Score (%)']:.1f}%", best_job["Job Title"][:34], "#f59e0b")

    report_md = build_analysis_report_md(
        pred_category=pred_category,
        top3_preds=top3_preds,
        candidate_skills=candidate_skills,
        recs_df=recs_df,
        pred_details=pred_details,
        roadmap_md=st.session_state["roadmap_md"],
    )
    dl_col, _ = st.columns([1.4, 3.6])
    with dl_col:
        st.download_button(
            "Download Full Career Report (.md)",
            data=report_md,
            file_name="nextstep_career_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    tab_overview, tab_jobs, tab_roadmap, tab_chat = st.tabs(
        [
            "Overview & Skills",
            "Job Matches & Skill Gap",
            "Career Roadmap (AI)",
            "AI Career Assistant (RAG)",
        ]
    )

    with tab_overview:
        left_col, right_col = st.columns([1.15, 1])
        with left_col:
            st.markdown("#### Extracted Skills")
            st.markdown(
                render_skill_pills(
                    candidate_skills,
                    variant="blue",
                    empty_msg="No dictionary skills detected — try including technical or domain keywords.",
                ),
                unsafe_allow_html=True,
            )
            st.write("")
            with st.expander("Preview Extracted Resume Text"):
                st.write(st.session_state["resume_text"])

        with right_col:
            st.markdown("#### Top-3 Predicted Career Categories")
            if pred_details and pred_details.get("used_hybrid"):
                st.markdown(confidence_badge_html(pred_details["confidence_level"]), unsafe_allow_html=True)
                st.write("")

            for rank, (cat_name, conf) in enumerate(top3_preds, start=1):
                st.write(f"**#{rank} {cat_name.title()}** — `{conf:.2f}%`")
                st.progress(min(max(conf / 100.0, 0.0), 1.0))

            if pred_details and pred_details.get("used_hybrid"):
                bert_pct = int(round(pred_details["bert_weight"] * 100))
                sem_pct = 100 - bert_pct
                st.caption(
                    f"Adaptive weighting: **{bert_pct}% DistilBERT** / **{sem_pct}% Semantic Domain Match**"
                )
                with st.expander("Compare Models (Hybrid vs Raw DistilBERT vs Semantic)"):
                    rows = []
                    for i in range(max(len(top3_preds), len(pred_details["raw_distilbert_top"]), len(pred_details["semantic_top"]))):
                        h = top3_preds[i] if i < len(top3_preds) else ("—", 0.0)
                        b = pred_details["raw_distilbert_top"][i] if i < len(pred_details["raw_distilbert_top"]) else ("—", 0.0)
                        s = pred_details["semantic_top"][i] if i < len(pred_details["semantic_top"]) else ("—", 0.0)
                        rows.append(
                            {
                                "Rank": f"#{i + 1}",
                                "Hybrid Final": f"{h[0].title()} ({h[1]:.1f}%)" if h[0] != "—" else "—",
                                "Raw DistilBERT": f"{b[0].title()} ({b[1]:.1f}%)" if b[0] != "—" else "—",
                                "Semantic Match": f"{s[0].title()} ({s[1]:.1f}%)" if s[0] != "—" else "—",
                            }
                        )
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    if pred_details["confidence_level"] == "Low":
                        st.caption(
                            "Raw DistilBERT had low confidence because this resume format differs from its "
                            "training dataset (`Resume.csv`). Semantic matching stabilized the final prediction."
                        )

    with tab_jobs:
        st.markdown("#### Match Overview Chart")
        chart_df = recs_df.copy()
        chart_df["Role"] = [f"#{i + 1} {t[:24]}" for i, t in enumerate(chart_df["Job Title"])]
        chart_df = chart_df.set_index("Role")[["Match Score (%)", "Skill Coverage (%)"]]
        st.bar_chart(chart_df, height=260)

        st.markdown("#### Semantic Job Recommendations & Skill Gap Analysis")
        for idx, row in recs_df.iterrows():
            tier_label, tier_cls = match_tier_badge(row["Match Score (%)"])
            st.markdown(
                f"""
                <div class="job-card">
                    <div class="job-header">
                        <div class="job-title">#{idx + 1} &bull; {html.escape(row['Job Title'])}</div>
                        <span class="status-badge {tier_cls}">{tier_label} &bull; {row['Match Score (%)']:.1f}%</span>
                    </div>
                    <div class="job-meta">
                        <strong>{html.escape(row['Company'])}</strong> &bull;
                        {html.escape(row['Location'])} &bull;
                        Exp: {html.escape(row['Experience'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c_score, c_cov = st.columns(2)
            with c_score:
                st.caption(f"Semantic Match Score: **{row['Match Score (%)']:.2f}%**")
                st.progress(min(max(row["Match Score (%)"] / 100.0, 0.0), 1.0))
            with c_cov:
                st.caption(f"Required Skill Coverage: **{row['Skill Coverage (%)']:.2f}%**")
                st.progress(min(max(row["Skill Coverage (%)"] / 100.0, 0.0), 1.0))

            c_match, c_miss = st.columns(2)
            with c_match:
                st.markdown("**Matched Skills**")
                st.markdown(
                    render_skill_pills(row["Matched Skills"], variant="green", empty_msg="No direct skill overlap"),
                    unsafe_allow_html=True,
                )
            with c_miss:
                st.markdown("**Missing Skills to Learn**")
                st.markdown(
                    render_skill_pills(row["Missing Skills"], variant="amber", empty_msg="No missing skills!"),
                    unsafe_allow_html=True,
                )
            st.write("")

        with st.expander("View & Export Summary Table"):
            display_df = recs_df[
                ["Job Title", "Company", "Location", "Experience", "Match Score (%)", "Skill Coverage (%)", "Matched Skills", "Missing Skills"]
            ].copy()
            display_df["Matched Skills"] = display_df["Matched Skills"].apply(lambda x: ", ".join(x))
            display_df["Missing Skills"] = display_df["Missing Skills"].apply(lambda x: ", ".join(x))
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Job Matches (.csv)",
                data=display_df.to_csv(index=False),
                file_name="nextstep_job_matches.csv",
                mime="text/csv",
            )

    with tab_roadmap:
        st.markdown("#### Personalized Career Roadmap Generator")
        job_options = [
            f"#{i + 1}: {r['Job Title']} ({r['Company']})"
            for i, r in recs_df.iterrows()
        ]
        selected_idx = st.selectbox(
            "Select Target Job Role",
            options=list(range(len(job_options))),
            format_func=lambda i: job_options[i],
        )
        selected_job = recs_df.iloc[selected_idx]

        if st.button("Generate Personalized Roadmap", type="primary"):
            with st.spinner("Generating roadmap..."):
                roadmap_md, note = generate_career_roadmap(
                    gemini_client=gemini_client,
                    target_role=selected_job["Job Title"],
                    candidate_skills=candidate_skills,
                    matched_skills=selected_job["Matched Skills"],
                    missing_skills=selected_job["Missing Skills"],
                    weeks=roadmap_weeks,
                )
                st.session_state["roadmap_md"] = roadmap_md
                st.session_state["roadmap_note"] = note
                st.session_state["roadmap_role"] = selected_job["Job Title"]

        if st.session_state["roadmap_md"]:
            if st.session_state["roadmap_note"]:
                st.info(st.session_state["roadmap_note"])
            st.markdown(st.session_state["roadmap_md"])
            st.download_button(
                "Download Roadmap (.md)",
                data=st.session_state["roadmap_md"],
                file_name="nextstep_career_roadmap.md",
                mime="text/markdown",
            )
        else:
            st.caption("Choose a target role above and click **Generate Personalized Roadmap**.")

    with tab_chat:
        st.markdown("#### Ask Your NextStep AI Career Mentor (RAG)")
        quick_cols = st.columns(3)
        quick_prompts = [
            "What skills should I learn first to get hired?",
            "How can I optimize my resume for ATS?",
            "Suggest 2 portfolio projects for my target role.",
        ]
        queued_question = None
        for col, q_text in zip(quick_cols, quick_prompts):
            if col.button(q_text, use_container_width=True):
                queued_question = q_text

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("Retrieved Knowledge Base Sources"):
                        for src in msg["sources"]:
                            st.markdown(f"- **{src['topic']}** (score: `{src['score']}`): {src['content']}")

        user_prompt = st.chat_input("Ask about resume tips, interview prep, or closing skill gaps...")
        active_question = queued_question or user_prompt

        if active_question:
            st.session_state["chat_history"].append({"role": "user", "content": active_question})
            with st.chat_message("user"):
                st.markdown(active_question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    rag_result = career_assistant_rag(
                        gemini_client=gemini_client,
                        embed_model=artifacts["embed_model"],
                        kb_embeddings=artifacts["kb_embeddings"],
                        question=active_question,
                        predicted_category=pred_category,
                        candidate_skills=candidate_skills,
                        target_job=best_job["Job Title"],
                        missing_skills=best_job["Missing Skills"],
                    )
                if rag_result.get("warning"):
                    st.info(rag_result["warning"])
                st.markdown(rag_result["answer"])
                with st.expander("Retrieved Knowledge Base Sources"):
                    for src in rag_result["sources"]:
                        st.markdown(f"- **{src['topic']}** (score: `{src['score']}`): {src['content']}")

            st.session_state["chat_history"].append(
                {
                    "role": "assistant",
                    "content": rag_result["answer"],
                    "sources": rag_result["sources"],
                }
            )


if __name__ == "__main__":
    main()
