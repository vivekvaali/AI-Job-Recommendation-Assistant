
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import os
import json
import re
import time
from datetime import datetime

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from google import genai

st.set_page_config(
    page_title="AI Job Recommendation Assistant",
    page_icon="💼",
    layout="wide"
)

st.title("AI Job Recommendation Assistant")
st.write(
    "Upload your resume to discover job opportunities "
    "matched with your skills, education and experience."
)

st.success("Application interface initialized!")

# Project asset locations
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(PROJECT_DIR, "job_recommendation.db")
EMBEDDINGS_PATH = os.path.join(PROJECT_DIR, "job_embeddings.npy")
MAPPING_PATH = os.path.join(PROJECT_DIR, "embedding_job_ids.npy")

@st.cache_resource
def load_project_data():

    connection = sqlite3.connect(DB_PATH)

    jobs = pd.read_sql_query(
        "SELECT * FROM ranked_jobs",
        connection
    )

    connection.close()

    embeddings = np.load(EMBEDDINGS_PATH)
    job_ids = np.load(MAPPING_PATH, allow_pickle=True)

    if len(embeddings) != len(job_ids):
        raise ValueError("Embedding mapping does not match.")

    return jobs, embeddings, job_ids

try:
    jobs, job_embeddings, embedding_job_ids = load_project_data()

    st.success(
        f"Successfully loaded {len(jobs):,} job records "
        "and their saved embeddings."
    )

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()

# Gemini API connection
try:
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=GEMINI_API_KEY)
except Exception as error:
    st.error(f"Gemini API connection failed: {error}")
    st.stop()


# Resume upload
st.header("1. Upload Your Resume")

uploaded_resume = st.file_uploader(
    "Upload your resume in PDF format",
    type=["pdf"]
)


def extract_resume_text(pdf_file):

    reader = PdfReader(pdf_file)

    pages = []

    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return "\n".join(pages)


def extract_candidate_profile(resume_text):

    # Remove personal contact information before sending to Gemini
    safe_text = re.sub(
        r'\S+@\S+\.\S+',
        '[EMAIL REDACTED]',
        resume_text
    )

    safe_text = re.sub(
        r'\+?\d[\d\s\-]{8,}\d',
        '[PHONE REDACTED]',
        safe_text
    )

    prompt = f"""
    Analyze this resume and return valid JSON only.

    Extract:
    1. education
    2. skills as a list
    3. experience
    4. projects
    5. job_preferences

    Rules:
    - Use only information in the resume.
    - Do not invent skills or experience.
    - Use empty lists when information is missing.
    - Return valid JSON without Markdown.

    Resume:
    {safe_text}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt
    )

    result = response.text.strip()
    result = re.sub(r"^```(?:json)?\s*", "", result)
    result = re.sub(r"\s*```$", "", result)

    return json.loads(result)


if uploaded_resume:

    if st.button("Analyze My Resume"):

        with st.spinner("Analyzing your resume..."):

            try:
                resume_text = extract_resume_text(uploaded_resume)

                if not resume_text.strip():
                    st.error("No readable text found in this PDF.")
                    st.stop()

                candidate_profile = extract_candidate_profile(
                    resume_text
                )

                st.session_state["candidate_profile"] = candidate_profile

                st.success("Resume analyzed successfully!")

                st.subheader("Extracted Candidate Profile")

                st.json(candidate_profile)

            except Exception as error:
                st.error(f"Resume analysis failed: {error}")

# AI Job Matching and Recommendation Engine

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def create_candidate_text(profile):

    skills = profile.get("skills", [])
    education = profile.get("education", [])
    experience = profile.get("experience", [])
    preferences = profile.get("job_preferences", [])

    if isinstance(skills, list):
        skills_text = " ".join(map(str, skills))
    else:
        skills_text = str(skills)

    education_text = json.dumps(education)
    experience_text = json.dumps(experience)
    preferences_text = json.dumps(preferences)

    return (
        skills_text + " " +
        education_text + " " +
        experience_text + " " +
        preferences_text
    )


def calculate_recommendations(profile, jobs, embeddings, job_ids):

    candidate_text = create_candidate_text(profile)

    # Generate candidate embedding
    model = load_embedding_model()

    candidate_embedding = model.encode(
        candidate_text,
        convert_to_tensor=True
    )

    # Calculate semantic similarity
    semantic_scores = util.cos_sim(
        candidate_embedding,
        embeddings
    ).cpu().numpy().flatten() * 100

    # Calculate TF-IDF similarity
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000
    )

    job_texts = jobs["job_text"].fillna("").tolist()

    tfidf_matrix = vectorizer.fit_transform(
        job_texts + [candidate_text]
    )

    tfidf_scores = util.cos_sim(
        # Use sklearn cosine similarity for TF-IDF matrices
        candidate_embedding,
        candidate_embedding
    ) if False else None

    from sklearn.metrics.pairwise import cosine_similarity

    text_scores = cosine_similarity(
        tfidf_matrix[-1],
        tfidf_matrix[:-1]
    ).flatten() * 100

    # Map saved embeddings to their corresponding job IDs
    embedding_index = {
        str(job_id): index
        for index, job_id in enumerate(job_ids)
    }

    jobs = jobs.copy()

    jobs["embedding_index"] = jobs["uniq_id"].astype(str).map(
        embedding_index
    )

    if jobs["embedding_index"].isna().any():
        raise ValueError("Some jobs have no matching saved embedding.")

    jobs["semantic_score"] = jobs["embedding_index"].apply(
        lambda index: semantic_scores[int(index)]
    )

    jobs["match_score"] = text_scores

    # Technical skill matching
    candidate_skills = [
        str(skill).lower()
        for skill in profile.get("skills", [])
    ]

    def match_skills(job_text):

        text = str(job_text).lower()
        matched = []

        for skill in candidate_skills:
            if skill and skill in text:
                matched.append(skill)

        return matched

    jobs["matched_skills"] = jobs["job_text"].apply(match_skills)

    jobs["skill_match_score"] = jobs["matched_skills"].apply(
        lambda skills: (
            len(skills) / len(candidate_skills) * 100
            if candidate_skills else 0
        )
    )

    # Combined recommendation score
    jobs["final_match_score"] = (
        jobs["match_score"] * 0.20 +
        jobs["skill_match_score"] * 0.30 +
        jobs["semantic_score"] * 0.50
    ).round(2)

    return jobs.sort_values(
        "final_match_score",
        ascending=False
    ).reset_index(drop=True)

from sklearn.feature_extraction.text import TfidfVectorizer

print("TF-IDF dependency added to application!")

# Preliminary eligibility indicators


def get_candidate_experience(profile):

    experience = profile.get("experience", [])
    total_months = 0

    for item in experience:

        duration = str(item.get("duration", "")).strip()

        if not duration:
            continue

        dates = re.findall(
            r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\\s+\\d{4}",
            duration,
            re.IGNORECASE
        )

        years = re.findall(r"\\d{4}", duration)

        if len(years) >= 2 and len(dates) >= 2:

            months = [
                "jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"
            ]

            start_month = months.index(dates[0][:3].lower()) + 1
            end_month = months.index(dates[1][:3].lower()) + 1

            start = datetime(int(years[0]), start_month, 1)
            end = datetime(int(years[1]), end_month, 1)

            total_months += max(
                0,
                (end.year - start.year) * 12 +
                end.month - start.month + 1
            )

    return round(total_months / 12, 2)


def check_job_experience(requirement, candidate_years):

    if candidate_years is None:
        return "Needs Review"

    requirement = str(requirement).lower()

    if "fresher" in requirement:
        return "Experience Suitable"

    numbers = re.findall(r"\d+(?:\.\d+)?", requirement)

    if not numbers:
        return "Needs Review"

    minimum = float(numbers[0])

    if candidate_years >= minimum:
        return "Experience Suitable"

    return "Experience Gap"


def check_job_seniority(title):

    title = str(title).lower()

    senior_terms = [
        "senior", "sr.", "lead", "staff",
        "principal", "director", "manager",
        "architect", "head of", "chief"
    ]

    if any(term in title for term in senior_terms):
        return "Review Seniority"

    return "No Senior Title Flag"


def add_eligibility_indicators(recommendations, profile):

    candidate_years = get_candidate_experience(profile)

    recommendations = recommendations.copy()

    recommendations["experience_status"] = (
        recommendations["experience"].apply(
            lambda value: check_job_experience(
                value, candidate_years
            )
        )
    )

    recommendations["seniority_status"] = (
        recommendations["jobtitle"].apply(
            check_job_seniority
        )
    )

    return recommendations


# Update the recommendation function
original_calculate_recommendations = calculate_recommendations

def calculate_recommendations_with_eligibility(
    profile, jobs, embeddings, job_ids
):

    recommendations = original_calculate_recommendations(
        profile, jobs, embeddings, job_ids
    )

    return add_eligibility_indicators(
        recommendations, profile
    )


calculate_recommendations = calculate_recommendations_with_eligibility


# ==========================================
# SECTION 2: JOB RECOMMENDATIONS
# ==========================================

if "candidate_profile" in st.session_state:

    st.header("2. Recommended Jobs")

    st.write(
        "Find job opportunities matched with your "
        "skills, education and experience."
    )

    if st.button("Find My Recommended Jobs"):

        with st.spinner("Matching your profile with job opportunities..."):

            try:
                recommendations = calculate_recommendations(
                    st.session_state["candidate_profile"],
                    jobs,
                    job_embeddings,
                    embedding_job_ids
                )

                st.session_state["recommendations"] = recommendations

                st.success("Job recommendations generated successfully!")

            except Exception as error:
                st.error(f"Recommendation error: {error}")


# Display recommendation results

if "recommendations" in st.session_state:

    recommendations = st.session_state["recommendations"]

    st.subheader("Your Top 20 Job Matches")

    for index, row in recommendations.head(20).iterrows():

        with st.expander(
            f"{index + 1}. {row['jobtitle']} | "
            f"Match Score: {row['final_match_score']:.2f}%"
        ):

            st.write("**Company:**", row["company"])
            st.write("**Experience:**", row["experience"])
            st.write("**Education:**", row["education"])
            st.write("**Location:**", row["joblocation_address"])
            st.write("**Matched Skills:**", row["matched_skills"])

            st.write(
                "**Experience Status:**",
                row["experience_status"]
            )

            st.write(
                "**Seniority Status:**",
                row["seniority_status"]
            )

            st.write(
                "**Semantic Score:**",
                round(row["semantic_score"], 2)
            )

            st.write(
                "**Skill Match Score:**",
                round(row["skill_match_score"], 2)
            )

    st.caption(
        "Dataset contains historical job listings, not current vacancies. "
        "Match scores indicate relevance, not hiring probability. "
        "Verify job requirements independently."
    )
