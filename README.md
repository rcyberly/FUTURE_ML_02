# Resume Screening ML Project

## 📌 Overview
This project automates resume screening using machine learning and natural language processing (NLP).  
It processes resumes, extracts skills, computes similarity with job descriptions, ranks candidates, and provides recruiter‑friendly dashboards.

---

## 🏗️ Project Structure


This is my project structure : resume-screening-ml/
│
├── main.py                # Your pipeline entry point
├── config.yaml            # Settings: file paths, skill list, scoring weights
├── README.md              # Documentation for setup and usage
│
├── notebooks/             # Jupyter notebooks for exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_skill_extraction.ipynb
│   ├── 04_similarity_scoring.ipynb
│   └── 05_candidate_ranking.ipynb
│
├── src/                   # Core Python modules
│   ├── preprocessing.py   # Text cleaning functions
│   ├── skill_extraction.py# NLP + regex skill extraction
│   ├── similarity.py      # Embedding + similarity scoring
│   ├── ranking.py         # Candidate ranking + skill gap analysis
│   ├── visualization.py   # Charts for recruiter reports
│   └── utils.py           # Helpers (load text, generate PDF, etc.)
│
├── reports/               # Output reports
│   ├── candidate_scores.csv
│   ├── recruiter_summary.pdf
│   └── skill_gap_analysis.json
│
├── tests/                 # Unit tests
│   ├── test_preprocessing.py
│   ├── test_skill_extraction.py
│   └── test_similarity.py
│
└── venv/               



---

## 📓 Notebooks
- **01_data_exploration.ipynb** → Inspect resumes and job description, word frequency analysis, visualization.  
- **02_preprocessing.ipynb** → Clean text, compare raw vs cleaned resumes, visualize length distributions.  
- **03_skill_extraction.ipynb** → Extract skills, count frequencies, visualize top skills.  
- **04_similarity.ipynb** → Compute TF‑IDF + cosine similarity between resumes and job description.  
- **05_ranking.ipynb** → Combine skills + similarity into weighted scores, run skill gap analysis.  
- **06_dashboard_prototype.ipynb** → Prototype recruiter‑friendly visuals (charts, filters, heatmaps).  

---

## 🚀 Streamlit Dashboard
The recruiter dashboard (`dashboard.py`) provides:
- Candidate ranking chart  
- Interactive score filter  
- Skill gap heatmap  

### Run the dashboard
```bash
pip install -r requirements.txt
streamlit run dashboard.py
Requirements
Python 3.10 or 3.11

Libraries: pandas, pyyaml, matplotlib, seaborn, scikit-learn, streamlit

Workflow
Load resumes and job description.

Preprocess text (cleaning, normalization).

Extract skills from resumes.

Compute similarity scores.

Rank candidates using weighted formula.

Visualize results in notebooks and dashboard.


Future Enhancements
Use embeddings (Sentence Transformers) for richer similarity scoring.

Add export options (CSV/PDF) in dashboard.

Integrate evaluation metrics if labeled data is available.

Deploy dashboard to Streamlit Cloud or Heroku.


I used this command here : python -m spacy download en_core_web_sm




