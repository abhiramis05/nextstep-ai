"""Attractive Streamlit web interface for NextStep AI."""

from __future__ import annotations

import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from core import (
    build_gemini_client,
    career_assistant_rag,
    extract_text_from_bytes,
    generate_career_roadmap,
    load_artifacts,
    predict_resume_category,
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
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
        padding: 2rem 2.25rem;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.18);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 1rem;
        opacity: 0.92;
        margin: 0;
        max-width: 760px;
    }
    .kpi-card {
        background: linear-gradient(180deg, rgba(255,255,255,0.06), rgba(255,255,255,0.02));
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-top: 4px solid #0ea5e9;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.75;
        margin-bottom: 0.25rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        line-height: 1.25;
        word-break: break-word;
    }
    .skill-pill {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.28rem 0.2rem 0;
    }
    .pill-blue {
        background: rgba(14, 165, 233, 0.14);
        color: #0284c7;
        border: 1px solid rgba(14, 165, 233, 0.35);
    }
    .pill-green {
        background: rgba(16, 185, 129, 0.14);
        color: #059669;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .pill-amber {
        background: rgba(245, 158, 11, 0.15);
        color: #d97706;
        border: 1px solid rgba(245, 158, 11, 0.38);
    }
    .job-card {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
        background: rgba(148, 163, 184, 0.05);
    }
    .job-title {
        font-size: 1.12rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .job-meta {
        font-size: 0.9rem;
        opacity: 0.82;
        margin-bottom: 0.65rem;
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
    cls = {"blue": "pill-blue", "green": "pill-green", "amber": "pill-amber"}.get(variant, "pill-blue")
    return "".join(
        f"<span class='skill-pill {cls}'>{html.escape(str(skill))}</span>"
        for skill in skills
    )


def render_kpi_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults = {
        "resume_text": "",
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
            <div class="hero-badge">AI CAREER INTELLIGENCE &bull; DISTILBERT + RAG + GEMINI</div>
            <div class="hero-title">NextStep AI</div>
            <p class="hero-subtitle">
                Upload your resume to classify your career domain, discover semantic job matches,
                analyze skill gaps, generate a week-by-week roadmap, and chat with your AI career mentor.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configuration")
        default_dir = os.environ.get("NEXTSTEP_ARTIFACTS_DIR", str(Path(__file__).resolve().parent))
        artifacts_dir = st.text_input(
            "Model & Data Folder",
            value=default_dir,
            help="Folder containing nextstep_distilbert_clf/, label_encoder.joblib, jobs_pool.pkl, and job_embeddings.pt",
        )
        api_key_input = st.text_input(
            "Gemini API Key (optional)",
            value=get_setting("GEMINI_API_KEY"),
            type="password",
            help="Leave blank to use offline RAG & roadmap fallback.",
        )
        gdrive_url_input = st.text_input(
            "Google Drive Model Link (optional)",
            value=get_setting("MODEL_GDRIVE_URL"),
            help="Shared Google Drive folder or zip link if model files are not local.",
        )
        top_n_jobs = st.slider("Top Job Recommendations", min_value=3, max_value=15, value=5)
        roadmap_weeks = st.slider("Roadmap Duration (Weeks)", min_value=4, max_value=12, value=8, step=2)

        st.divider()
        try:
            artifacts = cached_load_artifacts(artifacts_dir, gdrive_url_input)
            st.success(
                f"Models ready on **{artifacts['device'].upper()}** "
                f"({len(artifacts['jobs_pool']):,} jobs indexed)"
            )
        except Exception as err:  # noqa: BLE001
            st.error("Model files not found yet.")
            st.caption(str(err))
            artifacts = None

    if artifacts is None:
        st.warning(
            "Export your trained model and job embeddings from Colab first (see the setup guide), "
            "or point **Model & Data Folder** in the sidebar to the folder containing them."
        )
        st.stop()

    gemini_client = build_gemini_client(api_key_input)

    st.subheader("1. Provide Your Resume")
    tab_upload, tab_paste = st.tabs(["Upload Resume File", "Paste Resume Text"])

    candidate_input_text = ""
    with tab_upload:
        uploaded = st.file_uploader(
            "Choose a PDF, DOCX, or TXT resume",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            try:
                candidate_input_text = extract_text_from_bytes(uploaded.name, uploaded.getvalue())
                st.success(f"Loaded **{uploaded.name}** ({len(candidate_input_text):,} characters extracted).")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read file: {exc}")

    with tab_paste:
        col_sample, _ = st.columns([1, 3])
        with col_sample:
            if st.button("Load Sample Resume", use_container_width=True):
                st.session_state["resume_text"] = SAMPLE_RESUME
        pasted = st.text_area(
            "Paste your resume text here",
            value=st.session_state["resume_text"],
            height=180,
            placeholder="Paste resume summary, skills, projects, and experience...",
        )
        if pasted.strip():
            candidate_input_text = pasted.strip()

    analyze_clicked = st.button("Analyze My Career Fit", type="primary", use_container_width=True)

    if analyze_clicked:
        active_text = candidate_input_text.strip() or st.session_state["resume_text"].strip()
        if not active_text:
            st.warning("Please upload a resume file or paste resume text first.")
        else:
            with st.spinner("Running DistilBERT classifier, skill extractor, and semantic job matcher..."):
                pred_cat, top3_preds = predict_resume_category(
                    active_text,
                    artifacts["tokenizer"],
                    artifacts["dl_model"],
                    artifacts["label_encoder"],
                    top_k=3,
                )
                skills, recs_df = recommend_with_skill_gap(
                    active_text,
                    artifacts["embed_model"],
                    artifacts["jobs_pool"],
                    artifacts["job_embeddings"],
                    top_n=top_n_jobs,
                )
                st.session_state["resume_text"] = active_text
                st.session_state["analysis"] = {
                    "pred_category": pred_cat,
                    "top3_preds": top3_preds,
                    "skills": skills,
                    "recs_df": recs_df,
                }
                st.session_state["roadmap_md"] = ""
                st.session_state["chat_history"] = []

    analysis = st.session_state["analysis"]
    if analysis is None:
        st.info("Upload or paste your resume above and click **Analyze My Career Fit** to view insights.")
        return

    pred_category: str = analysis["pred_category"]
    top3_preds: list[tuple[str, float]] = analysis["top3_preds"]
    candidate_skills: list[str] = analysis["skills"]
    recs_df: pd.DataFrame = analysis["recs_df"]
    best_job = recs_df.iloc[0]

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Predicted Domain", pred_category.title())
    with k2:
        render_kpi_card("Classifier Confidence", f"{top3_preds[0][1]:.1f}%")
    with k3:
        render_kpi_card("Skills Detected", str(len(candidate_skills)))
    with k4:
        render_kpi_card("Top Job Match", f"{best_job['Match Score (%)']:.1f}%")

    tab_overview, tab_jobs, tab_roadmap, tab_chat = st.tabs(
        [
            "Overview & Skills",
            "Job Matches & Skill Gap",
            "Career Roadmap (AI)",
            "AI Career Assistant (RAG)",
        ]
    )

    with tab_overview:
        left_col, right_col = st.columns([1.2, 1])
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
            with st.expander("Preview Extracted Resume Text"):
                st.write(st.session_state["resume_text"])

        with right_col:
            st.markdown("#### Top-3 Predicted Career Categories")
            for cat_name, conf in top3_preds:
                st.write(f"**{cat_name.title()}** — {conf:.2f}%")
                st.progress(min(max(conf / 100.0, 0.0), 1.0))

    with tab_jobs:
        st.markdown("#### Semantic Job Recommendations & Skill Gap Analysis")
        for idx, row in recs_df.iterrows():
            st.markdown(
                f"""
                <div class="job-card">
                    <div class="job-title">#{idx + 1} &bull; {html.escape(row['Job Title'])}</div>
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

        with st.expander("View Summary Table"):
            display_df = recs_df[
                ["Job Title", "Company", "Location", "Match Score (%)", "Skill Coverage (%)", "Matched Skills", "Missing Skills"]
            ].copy()
            display_df["Matched Skills"] = display_df["Matched Skills"].apply(lambda x: ", ".join(x))
            display_df["Missing Skills"] = display_df["Missing Skills"].apply(lambda x: ", ".join(x))
            st.dataframe(display_df, use_container_width=True, hide_index=True)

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
