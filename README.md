# AI Resume Analyzer

Flask-based resume analyzer that compares a resume PDF against a job description and returns a scored match report with skills, gaps, and improvement suggestions.

## What You Need

- Python 3.10+ recommended, Python 3.11 works well with this project
- `pip`
- Internet access the first time you run the app, so model files can be downloaded and cached

## Project Files

- `app.py` - Flask web app
- `nlp_engine.py` - scoring, segmentation, embeddings, NER, and guardrails
- `utils.py` - skill extraction helpers
- `requirements.txt` - Python dependencies
- `templates/` - HTML pages
- `static/uploads/` - uploaded resume PDFs
- `sample_job_description.txt` - sample job description for testing
- `create_test_resume.py` - optional helper to generate a sample resume PDF
- `preload_models.py` - optional helper to download model files in advance

## Step-by-Step Setup

### 1) Clone the repository

```powershell
git clone https://github.com/uttamaPrh/cv.git
cd cv
```

### 2) Create a virtual environment

```powershell
python -m venv .venv
```

### 3) Activate the virtual environment

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run this once in the same window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 4) Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5) Optional: preload model files

This step downloads the sentence-transformer, cross-encoder, and NER model files before you start the app.

```powershell
python preload_models.py
```

If the download stops or times out, run the command again. The files are cached locally after the first successful download.

### 6) Start the app

```powershell
python app.py
```

Open the app in your browser:

```text
http://127.0.0.1:5000
```

## How To Test The App

### Option A: Use your own resume

1. Upload a resume PDF on the home page.
2. Paste a job description into the text box.
3. Click **Analyze Match**.
4. Review the match score, skill coverage, missing skills, and score breakdown.

### Option B: Generate a sample resume

If you want a quick test file, generate one with:

```powershell
python create_test_resume.py
```

This creates a sample PDF in `static/uploads/sample_resume.pdf`.

You can then use that file together with `sample_job_description.txt` to test the app.

## Expected Output

The result page shows:

- Overall match score
- Jaccard overlap
- TF-IDF similarity
- Embedding similarity
- Hybrid score
- Cross-encoder boost
- Matched skills
- Missing skills
- Suggestions to improve the resume

## Implementation Methodology

The analyzer uses a layered pipeline so it can score both structured and unstructured resumes:

1. PDF ingestion and text extraction
	- The uploaded resume is saved to `static/uploads/`.
	- PyMuPDF (`fitz`) extracts the full raw PDF text.
	- A layout-based parser also tries to split the document into sections such as Summary, Experience, Skills, and Education.
	- The app prefers raw text for scoring so skills are not lost when a section is missed during layout segmentation.

2. Text normalization
	- The job description and resume text are converted to lowercase.
	- Common abbreviations are expanded before matching.
	- Examples: `AWS -> Amazon Web Services`, `ML -> Machine Learning`, `CI/CD -> Continuous Integration and Continuous Deployment`.

3. Skill extraction
	- A rule-based matcher scans the resume for a curated skill vocabulary.
	- Extracted skills are canonicalized so aliases map to the same skill.
	- Ontology expansion adds related concepts, for example `Flask` can imply `Python`, `backend`, and `web framework`.
	- A fallback NER pass is available, but if it is unavailable the analyzer still works with rule-based matching.

4. Matching and ranking
	- Resume text is compared against the job description using lexical overlap, a lightweight TF-IDF-style similarity, and an embedding-based semantic score when the model is available.
	- The final report combines these signals with a small cross-encoder bonus when the model is loaded.

5. Resume completeness
	- Completeness is estimated from the presence of key sections, contact information, word count, bullet density, and detected skills.
	- This is intended as a practical heuristic, not a perfect ATS simulation.

## Formulas Used

The current implementation uses the following formulas and heuristics.

### 1) Jaccard Similarity

Used for lexical overlap between normalized resume text and job description text.

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

Where $A$ and $B$ are the token sets from the job description and resume.

### 2) Lightweight TF-IDF-Style Similarity

The app builds a simple weighted token vector for each text and computes cosine similarity.

$$
cosine(x, y) = \frac{x \cdot y}{\|x\|\,\|y\|}
$$

The token weight is based on term frequency plus a small inverse-document-frequency style adjustment:

$$
w(t) = \text{tf}(t) \times \left(1 + \frac{N}{1 + \text{df}(t)}\right)
$$

Where:
- $\text{tf}(t)$ = frequency of token $t$
- $\text{df}(t)$ = number of texts containing token $t$
- $N$ = number of texts in the comparison set, currently 2

### 3) Embedding Similarity

When the embedding model is available, the app computes cosine similarity between sentence-transformer embeddings:

$$
embedding score = \cos(\mathbf{e}_{job}, \mathbf{e}_{resume})
$$

If the model cannot load quickly, the score safely falls back to `0` so the app stays responsive.

### 4) Coverage Percentage

Coverage is based on actionable job skills that also appear in the resume.

$$
coverage = \frac{|S_{matched}|}{\max(1, |S_{job}|)} \times 100
$$

Where:
- $S_{matched}$ = matched concrete skills
- $S_{job}$ = concrete skills found in the job description

Generic labels such as `backend`, `frontend`, and `framework` are excluded from the displayed coverage list because they are not specific skills.

### 5) Final Match Score

The final match score uses the hybrid score and a keyword stuffing penalty:

$$
combined = 0.9 \times hybrid + 0.1 \times cross-encoder boost
$$

$$
final score = \max(0, combined \times penalty)
$$

Where the penalty is a guardrail that reduces scores when the text is overly repetitive.

### 6) Resume Completeness Score

Completeness is a weighted heuristic built from several signals:

$$
completeness = section score + skill score + length score + format score
$$

The current weights are:

$$
section score = \frac{n_{sections}}{5} \times 50
$$

$$
skill score = \min(n_{skills}, 10) \times 2
$$

$$
length score = \min\left(\frac{word count}{300} \times 20, 20\right)
$$

$$
format score = \min\left(\frac{bullet count}{10} \times 10, 10\right)
$$

Section detection looks for:
- Summary / Profile / Objective
- Experience / Work History / Employment
- Education
- Skills / Technical Skills / Core Competencies
- Contact info such as email, phone, LinkedIn, or GitHub

## Scoring Notes

- The analyzer is intentionally heuristic-based, so it is good at practical matching but not a full ATS replacement.
- Resumes with strong layout formatting, section headings, and explicit technologies score more accurately.
- If a resume is for a different role than the job description, the report will correctly show lower coverage even if the resume is strong in another domain.

## Troubleshooting

- If the app does not start, confirm that your virtual environment is active.
- If model downloads are slow, run `python preload_models.py` again and wait for the cache to finish.
- If the browser page loads but submission seems slow the first time, that is usually the model cache warming up.
- If PowerShell blocks activation scripts, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again.

## Notes

- Do not commit `.venv/` or generated upload files.
- The app stores uploaded PDFs in `static/uploads/`.
