
import streamlit as st
import fitz
import json
import os
import html

from google import genai


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="ResumeIQ | AI Resume Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F7F7FB;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #EAE8F1;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #6849D8;
    padding: 15px 0 35px;
}

.hero {
    background: linear-gradient(120deg, #6849D8, #9178EC);
    border-radius: 20px;
    padding: 35px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    font-size: 30px;
    font-weight: 750;
    color: white;
    margin-bottom: 10px;
}

.hero p {
    color: #EEE9FF;
    font-size: 14px;
    line-height: 1.7;
}

.section-heading {
    font-size: 21px;
    font-weight: 700;
    color: #29243D;
    margin: 25px 0 15px;
}

.card {
    background: white;
    border: 1px solid #EAE8F2;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
    min-height: 125px;
}

.card-title {
    font-size: 14px;
    color: #77738A;
    font-weight: 500;
    margin-bottom: 12px;
}

.card-value {
    font-size: 30px;
    font-weight: 750;
    color: #30264F;
}

.card-description {
    color: #858197;
    font-size: 13px;
    margin-top: 8px;
    line-height: 1.6;
}

.score-card {
    background: #FFFFFF;
    border: 1px solid #EAE8F2;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
}

.score-circle {
    width: 145px;
    height: 145px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 20px auto;
}

.score-inner {
    width: 118px;
    height: 118px;
    border-radius: 50%;
    background: white;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.score-number {
    font-size: 34px;
    font-weight: 800;
    color: #6849D8;
}

.score-caption {
    font-size: 11px;
    color: #89849B;
}

.skill {
    display: inline-block;
    padding: 8px 13px;
    margin: 5px;
    background: #F1EEFC;
    color: #6749C9;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 600;
}

.feedback {
    padding: 14px;
    background: #F8F7FC;
    border-radius: 10px;
    margin: 10px 0;
    color: #555168;
    font-size: 14px;
    line-height: 1.6;
}

.stButton > button {
    border-radius: 9px;
    min-height: 43px;
    font-weight: 600;
}

.stButton > button[kind="primary"] {
    background: #6849D8;
    border: none;
    color: white;
}

.stProgress > div > div > div > div {
    background: #7354DB;
}

.footer {
    text-align: center;
    padding: 30px;
    color: #9692A5;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

if "analysis" not in st.session_state:
    st.session_state["analysis"] = None

if "analysis_mode" not in st.session_state:
    st.session_state["analysis_mode"] = None


# =====================================================
# 4. GEMINI API CONFIGURATION
# =====================================================

def get_gemini_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "Gemini API key is missing. "
            "Configure GEMINI_API_KEY."
        )

    return genai.Client(api_key=api_key)


# =====================================================
# 5. PDF TEXT EXTRACTION
# =====================================================

def extract_resume_text(uploaded_file):

    pdf_bytes = uploaded_file.getvalue()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    resume_text = ""

    for page in document:
        resume_text += page.get_text() + "\n"

    document.close()

    if not resume_text.strip():
        raise ValueError(
            "No readable text found in this PDF. "
            "Please upload a text-based resume."
        )

    return resume_text


# =====================================================
# 6. GEMINI RESUME ANALYSIS
# =====================================================

def analyze_resume(
    resume_text,
    mode,
    target_role="",
    job_description=""
):

    client = get_gemini_client()

    prompt = f"""
You are an expert AI resume analyst and career advisor.

Analyze the candidate's resume carefully.

RESUME CONTENT:
{resume_text}

ANALYSIS MODE:
{mode}

TARGET ROLE:
{target_role or "Not specified"}

JOB DESCRIPTION:
{job_description or "Not provided"}

Return a valid JSON object with the following fields:

overview:
A concise summary of the candidate.

resume_score:
An estimated resume quality score from 0 to 100.
Assess clarity, structure, content, skills and evidence.
This is not an official ATS score.

score_explanation:
Explain the score and assessment criteria.

technical_skills:
An array of technical skills found in the resume.

soft_skills:
An array of soft skills supported by resume evidence.

strengths:
An array of resume strengths.

weaknesses:
An array of areas that need improvement.

projects:
An array of project assessments.

experience:
An array of experience assessments.

career_recommendations:
An array of objects containing role and reason.

skill_gaps:
An array of useful skills to develop.
Do not assume a skill is absent merely because
it is not mentioned in the resume.

improvement_plan:
An array of practical recommendations.

rewritten_bullets:
An array of improved resume bullet points.
Never invent achievements or measurements.

ats_readability:
Explain extracted text readability and possible
formatting issues. Do not claim an actual ATS score.

job_match_score:
A score from 0 to 100 only if a job description
was supplied. Otherwise return null.

job_match_analysis:
Explain job alignment if a description was supplied.
Otherwise return null.

IMPORTANT:
- Never invent candidate qualifications.
- Separate missing evidence from missing skills.
- Give practical and clear recommendations.
- Do not guarantee employment.
- Focus on the selected analysis mode.
- Return valid JSON only.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    result = json.loads(response.text)

    score = result.get("resume_score")

    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not 0 <= score <= 100
    ):
        raise ValueError("Invalid resume score received.")

    return result


# =====================================================
# 7. DISPLAY HELPER FUNCTIONS
# =====================================================

def safe_text(value):
    return html.escape(str(value))


def make_card(title, value, description):

    st.markdown(f"""
    <div class="card">
        <div class="card-title">{safe_text(title)}</div>
        <div class="card-value">{safe_text(value)}</div>
        <div class="card-description">
            {safe_text(description)}
        </div>
    </div>
    """, unsafe_allow_html=True)


def show_list(items):

    if not items:
        st.caption("No information available.")
        return

    if not isinstance(items, list):
        items = [items]

    for item in items:

        if isinstance(item, dict):
            item = json.dumps(item, ensure_ascii=False)

        st.markdown(
            f'<div class="feedback">{safe_text(item)}</div>',
            unsafe_allow_html=True
        )


def show_skills(items):

    if not items:
        st.caption("No skills identified.")
        return

    if not isinstance(items, list):
        items = [items]

    tags = "".join(
        f'<span class="skill">{safe_text(item)}</span>'
        for item in items
    )

    st.markdown(tags, unsafe_allow_html=True)


# =====================================================
# 8. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">ResumeIQ</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Resume Analysis",
            "Career Insights",
            "About"
        ]
    )

    st.divider()

    st.caption("AI Resume Intelligence Platform")
    st.caption("Version 1.0")


# =====================================================
# 9. MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">
    <h1>Understand Your Resume Better</h1>

    <p>
        Analyze your resume, discover your strengths,
        identify improvement areas and explore career opportunities.
    </p>
</div>
""", unsafe_allow_html=True)


# Get actual analysis results

data = st.session_state.get("analysis")


# =====================================================
# 10. RESUME ANALYSIS PAGE
# =====================================================

if page == "Resume Analysis":

    st.markdown(
        '<div class="section-heading">Analyze Your Resume</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload your resume and select the type of "
        "analysis you want."
    )

    uploaded_file = st.file_uploader(
        "Upload your resume",
        type=["pdf"],
        help="Upload a text-based PDF resume."
    )

    mode = st.selectbox(
        "Select analysis type",
        [
            "General Resume Analysis",
            "Job-Specific Analysis",
            "Career Guidance"
        ]
    )

    target_role = ""
    job_description = ""

    if mode in [
        "Job-Specific Analysis",
        "Career Guidance"
    ]:

        target_role = st.text_input(
            "Target career role",
            placeholder="Example: AI/ML Engineer"
        )

    if mode == "Job-Specific Analysis":

        job_description = st.text_area(
            "Job description",
            placeholder="Paste the job description here.",
            height=180
        )

    if uploaded_file:

        st.success(
            f"Selected file: {uploaded_file.name}"
        )

    if st.button(
        "Analyze Resume",
        type="primary",
        use_container_width=True
    ):

        if not uploaded_file:

            st.error("Please upload your resume.")

        elif (
            mode == "Job-Specific Analysis"
            and not job_description.strip()
        ):

            st.error(
                "Please enter the job description."
            )

        else:

            try:

                with st.spinner(
                    "Extracting resume information and analyzing..."
                ):

                    resume_text = extract_resume_text(
                        uploaded_file
                    )

                    if len(resume_text) > 40000:
                        resume_text = resume_text[:40000]

                    result = analyze_resume(
                        resume_text=resume_text,
                        mode=mode,
                        target_role=target_role,
                        job_description=job_description
                    )

                    st.session_state["analysis"] = result
                    st.session_state["analysis_mode"] = mode

                st.success(
                    "Your resume analysis is complete."
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Analysis failed: {error}"
                )


# =====================================================
# 11. DASHBOARD PAGE
# =====================================================

elif page == "Dashboard":

    if not data:

        st.info(
            "Upload and analyze a resume to see your dashboard."
        )

        if st.button("Go to Resume Analysis"):
            st.session_state["analysis"] = None
            st.rerun()

    else:

        st.markdown(
            '<div class="section-heading">Dashboard Overview</div>',
            unsafe_allow_html=True
        )

        score = int(data.get("resume_score", 0))

        technical_skills = data.get(
            "technical_skills", []
        )

        career_recommendations = data.get(
            "career_recommendations", []
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            make_card(
                "Resume Quality",
                f"{score}/100",
                "Estimated overall resume quality"
            )

        with col2:
            make_card(
                "Technical Skills",
                str(len(technical_skills)),
                "Skills identified in your resume"
            )

        with col3:
            make_card(
                "Career Recommendations",
                str(len(career_recommendations)),
                "Potential career directions"
            )

        st.markdown(
            '<div class="section-heading">Resume Quality</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns([1, 2])

        with col1:

            score_degrees = score * 3.6

            st.markdown(f"""
            <div class="score-card">

                <div class="card-title">
                    Overall Resume Score
                </div>

                <div class="score-circle"
                    style="background:conic-gradient(
                    #7354DB {score_degrees}deg,
                    #EEEAF8 {score_degrees}deg 360deg);">

                    <div class="score-inner">

                        <div class="score-number">
                            {score}
                        </div>

                        <div class="score-caption">
                            OUT OF 100
                        </div>

                    </div>
                </div>

                <div class="card-description">
                    General resume quality assessment.
                </div>

            </div>
            """, unsafe_allow_html=True)

        with col2:

            st.markdown("### Candidate Overview")

            st.write(
                data.get("overview", "Not available")
            )

            st.markdown("### Score Explanation")

            st.write(
                data.get("score_explanation", "")
            )

            st.progress(score / 100)

        st.markdown(
            '<div class="section-heading">Skills Analysis</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Technical Skills")

            show_skills(
                data.get("technical_skills", [])
            )

        with col2:

            st.markdown("#### Soft Skills")

            show_skills(
                data.get("soft_skills", [])
            )

        st.markdown(
            '<div class="section-heading">Resume Feedback</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Strengths")

            show_list(
                data.get("strengths", [])
            )

        with col2:

            st.markdown("#### Areas to Improve")

            show_list(
                data.get("weaknesses", [])
            )

        with st.expander("Project Analysis"):

            show_list(
                data.get("projects", [])
            )

        with st.expander("Experience Analysis"):

            show_list(
                data.get("experience", [])
            )

        with st.expander("Resume Readability"):

            st.write(
                data.get("ats_readability", "Not available")
            )

        st.divider()

        st.download_button(
            "Download Analysis Report",
            data=json.dumps(
                data,
                indent=2,
                ensure_ascii=False
            ),
            file_name="resume_analysis.json",
            mime="application/json",
            use_container_width=True
        )

        st.caption(
            "AI-generated recommendations are advisory. "
            "Review suggestions before editing your resume."
        )


# =====================================================
# 12. CAREER INSIGHTS PAGE
# =====================================================

elif page == "Career Insights":

    if not data:

        st.info(
            "Analyze your resume first to view career insights."
        )

    else:

        st.markdown(
            '<div class="section-heading">Career Recommendations</div>',
            unsafe_allow_html=True
        )

        recommendations = data.get(
            "career_recommendations", []
        )

        if recommendations:

            for item in recommendations:

                if isinstance(item, dict):

                    role = item.get(
                        "role", "Suggested career"
                    )

                    reason = item.get("reason", "")

                else:

                    role = str(item)
                    reason = ""

                make_card(
                    "Recommended Career",
                    role,
                    reason
                )

        else:

            st.info("No recommendations available.")

        st.markdown(
            '<div class="section-heading">Skills to Develop</div>',
            unsafe_allow_html=True
        )

        show_list(
            data.get("skill_gaps", [])
        )

        st.markdown(
            '<div class="section-heading">Improvement Plan</div>',
            unsafe_allow_html=True
        )

        show_list(
            data.get("improvement_plan", [])
        )

        st.markdown(
            '<div class="section-heading">Resume Bullet Improvements</div>',
            unsafe_allow_html=True
        )

        show_list(
            data.get("rewritten_bullets", [])
        )

        if data.get("job_match_score") is not None:

            st.markdown(
                '<div class="section-heading">Job Match Analysis</div>',
                unsafe_allow_html=True
            )

            st.metric(
                "Estimated Job Match",
                f"{data['job_match_score']}/100"
            )

            st.write(
                data.get("job_match_analysis", "")
            )


# =====================================================
# 13. ABOUT PAGE
# =====================================================

elif page == "About":

    st.markdown("## About ResumeIQ")

    st.write("""
    ResumeIQ is an AI-powered resume analysis platform
    designed for students, freshers and professionals.

    It helps users understand their resume quality,
    identify strengths, discover skills to develop,
    compare resumes against job requirements and
    explore career opportunities.
    """)

    st.markdown("### Main Features")

    show_list([
        "General resume quality analysis",
        "Job-specific resume matching",
        "Technical and soft skill identification",
        "Career recommendations",
        "Resume improvement suggestions",
        "Downloadable analysis report"
    ])

    st.markdown("### Technologies")

    show_skills([
        "Python",
        "Streamlit",
        "HTML",
        "CSS",
        "PyMuPDF",
        "Gemini API"
    ])


# =====================================================
# 14. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    ResumeIQ | AI-Powered Resume Analysis Platform
</div>
""", unsafe_allow_html=True)
