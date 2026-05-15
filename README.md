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

## Troubleshooting

- If the app does not start, confirm that your virtual environment is active.
- If model downloads are slow, run `python preload_models.py` again and wait for the cache to finish.
- If the browser page loads but submission seems slow the first time, that is usually the model cache warming up.
- If PowerShell blocks activation scripts, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again.

## Notes

- Do not commit `.venv/` or generated upload files.
- The app stores uploaded PDFs in `static/uploads/`.
