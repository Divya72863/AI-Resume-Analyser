import html
import json
import os

import fitz
import streamlit as st
from google import genai


# Streamlit must be started with: streamlit run app.py
st.set_page_config(
    page_title="ResumeIQ | Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f7f8fc; color: #20233a; }
    .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e8eaf2; }
    .brand { color: #6246d8; font-size: 1.55rem; font-weight: 800; padding: 1rem 0 1.5rem; }
    .hero { background: linear-gradient(120deg, #5538c7, #8068ed); color: white; border-radius: 22px; padding: 2.2rem 2.4rem; margin-bottom: 1.5rem; }
    .hero h1 { color: white; font-size: clamp(1.8rem, 3vw, 2.5rem); margin: 0 0 .6rem; letter-spacing: -.04em; }
    .hero p { color: #eeeaff; margin: 0; max-width: 720px; line-height: 1.65; }
    .eyebrow { color: #ded6ff; text-transform: uppercase; letter-spacing: .12em; font-weight: 700; font-size: .75rem; margin-bottom: .65rem; }
    .section-title { color: #27243b; font-size: 1.35rem; font-weight: 750; margin: 1.7rem 0 .9rem; }
    .panel { background: white; border: 1px solid #e8eaf2; border-radius: 16px; padding: 1.25rem 1.4rem; margin-bottom: 1rem; }
    .panel-label { color: #77768a; font-size: .85rem; font-weight: 600; }
    .panel-value { color: #30265a; font-size: 1.8rem; font-weight: 800; margin-top: .35rem; }
    .panel-note { color: #818094; font-size: .85rem; line-height: 1.5; margin-top: .3rem; }
    .tag { display: inline-block; background: #f0edff; color: #5e46c4; border-radius: 999px; padding: .42rem .75rem; margin: .2rem .25rem .2rem 0; font-size: .83rem; font-weight: 650; }
    .feedback { background: #fff; border: 1px solid #e8eaf2; border-left: 4px solid #8a75e8; border-radius: 10px; padding: .8rem 1rem; margin: .55rem 0; line-height: 1.55; }
    .score-wrap { background: white; border: 1px solid #e8eaf2; border-radius: 16px; padding: 1.3rem; text-align: center; }
    .score { color: #6246d8; font-size: 3rem; line-height: 1.1; font-weight: 800; }
    .muted { color: #77768a; }
    .footer { text-align: center; color: #9291a2; font-size: .8rem; padding: 2.5rem 0 1rem; }
    .stButton > button { border-radius: 10px; min-height: 2.8rem; font-weight: 700; }
    .stButton > button[kind="primary"] { background: #6246d8; border-color: #6246d8; }
    [data-testid="stFileUploader"] { background: white; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "analysis_mode" not in st.session_state:
    st.session_state.analysis_mode = None


def get_gemini_client():
    """Return a Gemini client using an environment variable or Streamlit secret."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except (KeyError, FileNotFoundError):
            api_key = None
    if not api_key:
        raise ValueError(
            "Gemini API key is not configured. Add GEMINI_API_KEY to your environment "
            "or Streamlit secrets."
        )
    return genai.Client(api_key=api_key)


def extract_resume_text(uploaded_file):
    """Extract selectable text from an uploaded PDF resume."""
    try:
        with fitz.open(stream=uploaded_file.getvalue(), filetype="pdf") as document:
            text = "\n".join(page.get_text() for page in document)
    except Exception as exc:
        raise ValueError("The uploaded file could not be read as a PDF.") from exc
    if not text.strip():
        raise ValueError(
            "No readable text was found. Please upload a text-based PDF rather than a scanned image."
        )
    return text


def analyze_resume(resume_text, mode, target_role="", job_description=""):
    client = get_gemini_client()
    prompt = f"""
You are an expert resume analyst and career advisor. Analyze the resume using only evidence in the document.

RESUME CONTENT:
{resume_text}

ANALYSIS MODE: {mode}
TARGET ROLE: {target_role or "Not specified"}
JOB DESCRIPTION: {job_description or "Not provided"}

Return one valid JSON object with these fields:
- overview: concise candidate summary
- resume_score: estimated resume quality score, number from 0 to 100 (not an official ATS score)
- score_explanation: explain the assessment
- technical_skills: array of technical skills found
- soft_skills: array of soft skills supported by evidence
- strengths: array of resume strengths
- weaknesses: array of practical improvement areas
- projects: array of project assessments
- experience: array of experience assessments
- career_recommendations: array of objects with role and reason
- skill_gaps: array of useful skills to consider developing; don't assume an unmentioned skill is absent
- improvement_plan: array of practical recommendations
- rewritten_bullets: array of improved resume bullet points; never invent achievements or metrics
- ats_readability: explain text readability and possible formatting issues; do not claim an actual ATS score
- job_match_score: number from 0 to 100 only when a job description was supplied, otherwise null
- job_match_analysis: explanation when a job description was supplied, otherwise null

Be specific, distinguish missing evidence from missing skills, do not guarantee employment, focus on the selected mode, and return JSON only.
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    if not response.text:
        raise ValueError("The AI returned an empty response. Please try again.")
    try:
        result = json.loads(response.text)
    except json.JSONDecodeError as exc:
        raise ValueError("The AI response could not be read. Please try again.") from exc
    score = result.get("resume_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 100:
        raise ValueError("The AI returned an invalid resume score. Please try again.")
    return result


def display_text(value):
    """Turn an AI response value into readable text instead of displaying raw JSON."""
    if isinstance(value, dict):
        return " · ".join(f"{key.replace('_', ' ').title()}: {val}" for key, val in value.items())
    if isinstance(value, list):
        return "; ".join(display_text(item) for item in value)
    return str(value)


def show_list(items, empty_message="Nothing to show yet."):
    if not items:
        st.caption(empty_message)
        return
    if not isinstance(items, list):
        items = [items]
    for item in items:
        safe = html.escape(display_text(item))
        st.markdown(f'<div class="feedback">{safe}</div>', unsafe_allow_html=True)


def show_skills(items, empty_message="No skills identified yet."):
    if not items:
        st.caption(empty_message)
        return
    if not isinstance(items, list):
        items = [items]
    tags = "".join(f'<span class="tag">{html.escape(display_text(item))}</span>' for item in items)
    st.markdown(tags, unsafe_allow_html=True)


def metric_card(label, value, note):
    st.markdown(
        f'<div class="panel"><div class="panel-label">{html.escape(str(label))}</div>'
        f'<div class="panel-value">{html.escape(str(value))}</div>'
        f'<div class="panel-note">{html.escape(str(note))}</div></div>',
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


with st.sidebar:
    st.markdown('<div class="brand">📄 ResumeIQ</div>', unsafe_allow_html=True)
    st.caption("Your resume, made easier to understand.")
    page = st.radio(
        "Workspace",
        ["Overview", "Analyze resume", "Career insights", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("AI-powered resume guidance")
    st.caption("Your uploaded PDF is analyzed for this session.")


st.markdown(
    '<div class="hero"><div class="eyebrow">Resume intelligence</div>'
    '<h1>Make your next career move with confidence.</h1>'
    '<p>Get clear, practical feedback on your resume, understand your strengths, and see where you can improve. Start by uploading a PDF resume.</p></div>',
    unsafe_allow_html=True,
)

data = st.session_state.analysis

if page == "Analyze resume":
    section("Start your resume review")
    st.write("Choose an analysis type, upload your PDF, and we’ll organize the feedback into an easy-to-read report.")

    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "1. Upload your resume (PDF)",
            type=["pdf"],
            help="Use a text-based PDF. Scanned image-only resumes may not be readable.",
        )
        mode = st.selectbox(
            "2. What would you like help with?",
            ["General Resume Analysis", "Job-Specific Analysis", "Career Guidance"],
        )
        target_role = ""
        job_description = ""
        if mode in ("Job-Specific Analysis", "Career Guidance"):
            target_role = st.text_input("Target role", placeholder="For example: Data Analyst")
        if mode == "Job-Specific Analysis":
            job_description = st.text_area(
                "Paste the job description",
                placeholder="Include the responsibilities and qualifications from the job listing.",
                height=160,
            )

        if uploaded_file:
            st.success(f"Ready to analyze: {uploaded_file.name}")

        analyze_clicked = st.button("Analyze my resume", type="primary", use_container_width=True)
        if analyze_clicked:
            if not uploaded_file:
                st.error("Please upload a PDF resume first.")
            elif mode == "Job-Specific Analysis" and not job_description.strip():
                st.error("Please paste the job description for a job-specific review.")
            else:
                try:
                    with st.spinner("Reading your resume and preparing your feedback…"):
                        resume_text = extract_resume_text(uploaded_file)
                        result = analyze_resume(
                            resume_text[:40000], mode, target_role, job_description
                        )
                        st.session_state.analysis = result
                        st.session_state.analysis_mode = mode
                    st.success("Your resume review is ready. Open Overview or Career insights to explore it.")
                except Exception as exc:
                    st.error(str(exc))

    if st.session_state.analysis:
        st.info("You already have a review in this session. Run another analysis above to replace it.")

elif page == "Overview":
    if not data:
        section("Your resume workspace")
        st.markdown(
            '<div class="panel"><h3 style="margin-top:0">Your feedback starts with one upload</h3>'
            '<p class="muted">Get an estimated quality score, a clear skills snapshot, and specific suggestions for improving your resume.</p></div>',
            unsafe_allow_html=True,
        )
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            metric_card("01 · Upload", "PDF resume", "Add a text-based PDF to begin")
        with col_b:
            metric_card("02 · Review", "AI feedback", "See strengths and improvement areas")
        with col_c:
            metric_card("03 · Plan", "Next steps", "Explore suggested roles and skills")
        if st.button("Get started", type="primary"):
            st.session_state._resume_page = "Analyze resume"
            st.rerun()
    else:
        section("Your resume at a glance")
        score = int(data.get("resume_score", 0))
        skills = data.get("technical_skills", [])
        recommendations = data.get("career_recommendations", [])
        col1, col2, col3 = st.columns(3)
        with col1:
            metric_card("Resume quality", f"{score}/100", "An estimate, not an official ATS score")
        with col2:
            metric_card("Technical skills", len(skills) if isinstance(skills, list) else 1, "Skills identified in your resume")
        with col3:
            metric_card("Career ideas", len(recommendations) if isinstance(recommendations, list) else 1, "Potential directions to explore")

        section("Resume quality")
        left, right = st.columns([1, 2])
        with left:
            st.markdown(
                f'<div class="score-wrap"><div class="panel-label">ESTIMATED SCORE</div>'
                f'<div class="score">{score}<span style="font-size:1rem;color:#858397"> / 100</span></div></div>',
                unsafe_allow_html=True,
            )
            st.progress(score / 100)
        with right:
            st.markdown("#### Candidate overview")
            st.write(data.get("overview", "No overview available."))
            st.markdown("#### How to read this score")
            st.write(data.get("score_explanation", "This score is an estimate based on the content provided."))

        section("Skills snapshot")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Technical skills")
            show_skills(data.get("technical_skills", []))
        with right:
            st.markdown("#### People skills")
            show_skills(data.get("soft_skills", []))

        section("What’s working and what to improve")
        left, right = st.columns(2)
        with left:
            st.markdown("#### Strengths")
            show_list(data.get("strengths", []))
        with right:
            st.markdown("#### Areas to improve")
            show_list(data.get("weaknesses", []))

        with st.expander("Project and experience feedback"):
            st.markdown("#### Projects")
            show_list(data.get("projects", []))
            st.markdown("#### Experience")
            show_list(data.get("experience", []))
        with st.expander("Resume readability"):
            st.write(data.get("ats_readability", "No readability feedback available."))

        st.divider()
        st.download_button(
            "Download your report (JSON)",
            data=json.dumps(data, indent=2, ensure_ascii=False),
            file_name="resume_analysis.json",
            mime="application/json",
        )
        st.caption("AI-generated suggestions are advisory. Review them before making changes to your resume.")

elif page == "Career insights":
    if not data:
        st.info("Analyze a resume first to see personalized career insights.")
        if st.button("Analyze a resume", type="primary"):
            st.session_state._resume_page = "Analyze resume"
            st.rerun()
    else:
        section("Career directions to explore")
        recommendations = data.get("career_recommendations", [])
        if not recommendations:
            st.caption("No career recommendations were returned for this review.")
        else:
            if not isinstance(recommendations, list):
                recommendations = [recommendations]
            for recommendation in recommendations:
                if isinstance(recommendation, dict):
                    role = recommendation.get("role", "Suggested career")
                    reason = recommendation.get("reason", "")
                else:
                    role, reason = str(recommendation), ""
                metric_card("Suggested role", role, reason)

        section("Skills you could build")
        show_list(data.get("skill_gaps", []), "No additional skills were suggested.")
        section("Practical improvement plan")
        show_list(data.get("improvement_plan", []), "No improvement steps were returned.")
        section("Resume bullet ideas")
        show_list(data.get("rewritten_bullets", []), "No rewritten bullet suggestions were returned.")
        if data.get("job_match_score") is not None:
            section("Job description comparison")
            st.metric("Estimated alignment", f"{data['job_match_score']}/100")
            st.write(data.get("job_match_analysis", ""))

else:
    section("About ResumeIQ")
    st.write(
        "ResumeIQ helps students and professionals understand how their resume reads, "
        "identify evidence-backed strengths, and plan practical improvements. "
        "It can also compare resume content with a job description and suggest career directions."
    )
    st.markdown("#### What you can do")
    show_list([
        "Review resume clarity and structure",
        "Explore technical and soft skills found in the document",
        "Compare a resume with a job description",
        "Get career ideas and practical improvement suggestions",
        "Download a copy of the analysis report",
    ])
    st.caption("ResumeIQ provides AI-generated guidance, not hiring decisions or guarantees.")

st.markdown('<div class="footer">ResumeIQ · Clearer resume feedback, one step at a time</div>', unsafe_allow_html=True)
