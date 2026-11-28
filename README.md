# AI Job Recommendation Assistant

An AI-powered job recommendation application that analyses a candidate's resume and recommends relevant job opportunities based on skills, education, experience, and profile relevance.

Built using Python, Streamlit, Google Gemini, TF-IDF, Sentence Transformers, semantic search, and SQLite.

## Project Overview

The AI Job Recommendation Assistant helps candidates discover relevant job opportunities by extracting information from their resumes and comparing their profiles with available job descriptions.

The application uses language models and machine learning-based matching techniques to generate personalised job recommendations.

## Key Features

- **Resume Parsing:** Extracts candidate information from PDF resumes using Google Gemini.
- **Profile Extraction:** Identifies education, skills, experience, projects, and job preferences.
- **Skill Matching:** Compares candidate skills with job description content.
- **Semantic Search:** Uses sentence embeddings to identify contextual similarity between candidate profiles and job listings.
- **Job Ranking:** Combines multiple matching scores to rank relevant opportunities.
- **Eligibility Indicators:** Provides preliminary experience and seniority indicators for job listings.
- **Interactive Interface:** Provides a user-friendly Streamlit application.

## Application Screenshots

### 1. Application Homepage

![Application Homepage](screenshots/homepage.png)

### 2. Resume Profile Extraction

![Resume Extraction](screenshots/resume_extract.png)

### 3. Job Recommendations

![Job Recommendations](screenshots/job_recommandation.png)

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| LLM Integration | Google Gemini API |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Text Matching | TF-IDF, Cosine Similarity |
| Semantic Search | Sentence Transformers, Embeddings |
| Database | SQLite |
| PDF Processing | PyPDF |
| Version Control | Git, GitHub |

## Job Matching Methodology

The application combines three matching components:

| Component | Weight |
|---|---:|
| TF-IDF Text Similarity | 20% |
| Skill Matching | 30% |
| Semantic Similarity | 50% |

The final matching score is calculated using the weighted combination of these components.

These scores represent profile relevance and are not a probability of getting hired.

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
├── notebooks/
│   ├── README.md
│   └── job_recommendation_pipeline.ipynb
│
└── screenshots/
    ├── README.md
    ├── homepage.png
    ├── resume_extract.png
    └── job_recommandation.png
```

## Dataset

The project uses a historical job-posting dataset from Kaggle:

[PromptCloud Naukri.com Job Dataset](https://www.kaggle.com/datasets/PromptCloudHQ/jobs-on-naukricom)

The dataset is used for development and experimentation. It does not represent live job vacancies.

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

### 3. Configure the Gemini API key

Create an environment variable named `GEMINI_API_KEY` containing your own Google Gemini API key.

Do not commit API keys or secret credentials to GitHub.

### 4. Prepare project data

The application requires these locally prepared files in the project directory:

- `job_recommendation.db`
- `job_embeddings.npy`
- `embedding_job_ids.npy`

These generated files are intentionally excluded from the public repository. Use the development notebook and the dataset source to prepare the required data files.

### 5. Run the application

```bash
streamlit run app.py
```

## Important Notes and Limitations

- The dataset contains historical job listings, not real-time vacancies.
- Job matching scores indicate relevance, not hiring probability.
- Experience and seniority indicators are preliminary checks and should not be treated as final eligibility decisions.
- Users should independently verify job requirements before applying.
- Resume information is processed to extract candidate profiles. Users should avoid sharing sensitive information unnecessarily.

## Future Enhancements

- Integration with live job sources.
- Improved job eligibility filtering.
- Enhanced skill extraction and matching.
- More advanced recommendation and ranking techniques.

## Author

**Vivek N K**

Information Science and Engineering

GitHub: [vivekvaali](https://github.com/vivekvaali)

---

*Developed as a personal project to explore AI-powered resume analysis, semantic search, and personalised job recommendations.*
