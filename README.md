# COSC645 – Resume-to-Job Matching

< [**Launch Live Application**](https://jpandher0-cosc645-app-ar0nlk.streamlit.app/) >

**Try it here:** [https://jpandher0-cosc645-app-ar0nlk.streamlit.app/](https://jpandher0-cosc645-app-ar0nlk.streamlit.app/)

A resume-to-job matching application that evaluates how closely a candidate's resume aligns with a job description using keyword matching, semantic similarity, and skill coverage.

## Features

- **Resume Upload:** Upload a resume in PDF, DOCX, or TXT format, or paste resume text directly.
- **Job Description Matching:** Compare a resume against a job description.
- **Match Score:** Generate an overall match score using multiple matching signals.
- **Skill Analysis:** Identify matched and missing skills based on the job's required skills.
- **Match Explanation:** Understand how keyword similarity, semantic similarity, and skill coverage contribute to the final score.

## Technologies

- Python
- Streamlit
- Sentence Transformers (`all-MiniLM-L6-v2`)
- scikit-learn
- PyTorch
- Pandas
- NumPy

[**Open the Live Application →**](https://jpandher0-cosc645-app-ar0nlk.streamlit.app/)

---

## Getting Started

To run the application locally, follow the installation instructions below.

### 1. Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/jpandher0/cosc645.git
```

Navigate into the project directory:

```bash
cd cosc645
```

### 2. Create a virtual environment

A virtual environment keeps the project's dependencies isolated from other Python projects.

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (Command Prompt):**

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

Upgrade pip and install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs the libraries required to run the application, including Streamlit, PyTorch, Sentence Transformers, and scikit-learn.

### 4. Verify the dataset

The resume and job matching dataset is included in the repository.

Make sure the following file exists:

```text
data/resume_data_for_ranking.csv
```

The application uses this dataset to initialize its TF-IDF vectorizer for keyword-based matching.

### 5. Run the application

From the root of the project directory, execute:

```bash
streamlit run app.py
```

Once Streamlit starts, open the local URL displayed in your terminal:

```text
http://localhost:8501
```

You should now be able to access the application in your browser.

## Using the Application

1. **Upload a Resume:** Upload a PDF, DOCX, or TXT file, or paste resume text directly into the application.
2. **Enter a Job Description:** Paste the job description you want to compare against.
3. **Enter Required Skills (Optional):** Provide the skills required for the position, one per line.
4. **Check Match:** Click the "Check match" button to evaluate the resume.
5. **Review Results:** View the overall match score, matching explanation, and breakdown of matched and missing skills.

## How Matching Works

The application combines multiple signals to calculate an overall resume-to-job match score:

- **Keyword Similarity:** Uses TF-IDF and cosine similarity to measure overlap in important words and phrases.
- **Semantic Similarity:** Uses the `all-MiniLM-L6-v2` Sentence Transformer model to evaluate how closely the resume and job description align in meaning.
- **Skill Coverage:** Measures how many of the job's specified required skills are represented in the resume.

The resulting score is presented on a 0–100 scale, along with an explanation of the matching results.

## Troubleshooting

**Missing module errors**

If Python reports that a module cannot be found, verify that your virtual environment is activated and reinstall the dependencies:

```bash
pip install -r requirements.txt
```

**Dataset not found**

If you encounter a `FileNotFoundError`, verify that `resume_data_for_ranking.csv` is located inside the `data/` directory at the project root.

**First-time model download**

On the first run, Sentence Transformers downloads the `all-MiniLM-L6-v2` model. An internet connection is required for the initial download. The model is cached locally for subsequent runs.

**Port already in use**

If port 8501 is already occupied, start the application on another port:

```bash
streamlit run app.py --server.port 8502
```

## Project Structure

```text
cosc645/
├── data/
│   └── resume_data_for_ranking.csv
├── app.py
├── combine_scores.py
├── keyword_baseline.py
├── semantic_matching.py
├── requirements.txt
└── README.md
```

## License

This project was developed as part of COSC645.