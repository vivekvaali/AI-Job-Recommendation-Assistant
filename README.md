# AI Job Recommendation Assistant

An AI-powered application that analyses candidate resumes and recommends relevant job opportunities based on skills, education, experience and preferences.

## Features

- Resume upload and PDF text extraction
- LLM-based candidate profile extraction using Gemini
- Structured candidate profile generation
- Job matching using TF-IDF
- Semantic search using Sentence Transformers embeddings
- Job relevance scoring and ranking
- Experience and seniority indicators
- Interactive Streamlit interface

## Technologies Used

- Python
- Streamlit
- Pandas
- SQLite
- Scikit-learn
- Sentence Transformers
- Gemini API
- TF-IDF
- Semantic Search
- Embeddings

## Dataset

The application uses a historical job-postings dataset sourced from Kaggle.

These records are historical examples and do not represent currently open vacancies.

## Project Setup

1. Clone this repository.
2. Install the required libraries:

   pip install -r requirements.txt

3. Configure your Gemini API key securely using an environment variable named GEMINI_API_KEY.
4. Ensure the required job database and embedding files are available in the project directory.
5. Run the application:

   streamlit run app.py

## Important Notes

- Match scores indicate relevance, not the probability of getting hired.
- Experience and seniority indicators are preliminary checks.
- Job requirements should be independently verified.
- Never commit API keys, personal resumes or private data.

## Author

Vivek
