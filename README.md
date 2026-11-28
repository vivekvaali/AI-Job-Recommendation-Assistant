# AI Job Recommendation Assistant

An AI-powered job recommendation application that analyses candidate resumes and recommends relevant job opportunities based on skills, education, experience and career preferences.

## Project Overview

The AI Job Recommendation Assistant uses Large Language Models (LLMs), Natural Language Processing (NLP) and semantic similarity techniques to understand candidate profiles and identify relevant job opportunities.

Candidates can upload their resumes in PDF format. The application extracts profile information, compares it with job postings and ranks opportunities based on relevance.

## Features

- **Resume Upload:** Upload resumes in PDF format.
- **AI Profile Extraction:** Uses Gemini API to extract education, skills, experience, projects and job preferences.
- **Structured Profile Generation:** Converts resume information into structured JSON.
- **TF-IDF Matching:** Compares candidate profiles with job descriptions using text similarity.
- **Semantic Search:** Uses Sentence Transformers embeddings to identify contextual similarities.
- **Skill Matching:** Identifies skills shared between candidate profiles and job descriptions.
- **Job Ranking:** Combines multiple relevance scores to rank job opportunities.
- **Eligibility Indicators:** Provides preliminary experience and seniority checks.
- **Interactive Interface:** Displays the top 20 recommendations using Streamlit.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | User interface |
| Gemini API | AI-powered resume profile extraction |
| Pandas | Data processing |
| SQLite | Job data storage |
| Scikit-learn | TF-IDF and cosine similarity |
| Sentence Transformers | Text embeddings |
| NumPy | Numerical operations |
| PyPDF | PDF text extraction |

## Recommendation Methodology

The application combines three matching components:

1. **TF-IDF similarity – 20%:** Measures textual similarity between candidate profiles and job descriptions.
2. **Skill matching – 30%:** Measures the proportion of candidate skills found in job descriptions.
3. **Semantic similarity – 50%:** Uses sentence embeddings to compare the meaning and context of candidate profiles and job descriptions.

The combined relevance score is calculated using these weights.

The final results are ranked by their combined scores. Experience and seniority indicators provide additional information for reviewing job suitability.

## Application Workflow

Resume PDF → Text Extraction → Gemini Profile Extraction → Structured Candidate Profile → TF-IDF and Skill Matching → Semantic Similarity → Combined Ranking → Top 20 Job Recommendations

## Dataset

The project uses a historical job-postings dataset sourced from Kaggle:

[PromptCloud – Jobs on Naukri.com](https://www.kaggle.com/datasets/PromptCloudHQ/jobs-on-naukricom)

The dataset contains historical job postings and should not be treated as a source of currently available vacancies.

## Project Structure

```text
AI-Job-Recommendation-Assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── job_recommendation.db       # Local data file (not included)
├── job_embeddings.npy          # Local embedding file (not included)
└── embedding_job_ids.npy       # Local mapping file (not included)
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/vivekvaali/AI-Job-Recommendation-Assistant.git
cd AI-Job-Recommendation-Assistant
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API Key

Obtain a Gemini API key and set it as an environment variable.

**Windows PowerShell:**
```powershell
$env:GEMINI_API_KEY="your_api_key"
```

**Linux / macOS:**
```bash
export GEMINI_API_KEY="your_api_key"
```

Never upload your actual API key to GitHub.

### 4. Prepare project data

The application requires the following files in the project directory:

- `job_recommendation.db`
- `job_embeddings.npy`
- `embedding_job_ids.npy`

These preprocessed files are not included in this public repository. They must be generated or obtained separately before running the application.

### 5. Run the application

```bash
streamlit run app.py
```

## Important Notes and Limitations

- The dataset contains historical job listings, not current vacancies.
- Match scores represent relevance and are not hiring probabilities.
- Experience and seniority checks are preliminary indicators, not definitive eligibility decisions.
- Recommendations depend on the information extracted from the uploaded resume.
- Job requirements should be independently verified before applying.
- A Gemini API key and the required local data files are necessary to run the application.

## Privacy and Security

- The application redacts detected email addresses and phone numbers before sending resume text to Gemini.
- API credentials are read through environment variables.
- Personal resumes, API keys, database files and embedding files should not be committed to the public repository.

## Author

**Vivek**

GitHub: [vivekvaali](https://github.com/vivekvaali)

---

*Developed as a personal project to explore AI-powered resume analysis, semantic search and personalized job recommendations.*
