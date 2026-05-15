import re
import datetime
from collections import defaultdict
import numpy as np

# Lazy imports for heavy libraries
_EMBED_MODEL = None
_CROSS_ENCODER = None
_NER_PIPE = None

def get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            raise RuntimeError('sentence-transformers is required for embeddings') from e
        _EMBED_MODEL = SentenceTransformer('all-distilroberta-v1')
    return _EMBED_MODEL

def get_cross_encoder():
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        try:
            from sentence_transformers import CrossEncoder
        except Exception as e:
            raise RuntimeError('sentence-transformers CrossEncoder required') from e
        _CROSS_ENCODER = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    return _CROSS_ENCODER

def get_ner_pipeline(model_name='jjzha/jobbert-base-cased'):
    global _NER_PIPE
    if _NER_PIPE is None:
        try:
            from transformers import pipeline
        except Exception as e:
            raise RuntimeError('transformers is required for NER pipeline') from e
        _NER_PIPE = pipeline('token-classification', model=model_name, aggregation_strategy='simple')
    return _NER_PIPE

# Simple abbreviation dictionary
ABBR = {
    'aws': 'amazon web services',
    'ml': 'machine learning',
    'ci/cd': 'continuous integration and continuous deployment',
    'db': 'database'
}

def normalize_text(text: str) -> str:
    if not text:
        return ''
    s = text.lower()
    for a,b in ABBR.items():
        s = re.sub(r'\b'+re.escape(a)+r'\b', b, s)
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def segment_pdf_by_layout(doc):
    """Segment a PyMuPDF document into logical sections.
    Returns dict with keys like 'experience','skills','summary','education','body'.
    """
    if doc is None:
        return {}
    segments = defaultdict(str)
    last_section = 'body'
    for page in doc:
        # get blocks and spans
        try:
            blocks = page.get_text('dict').get('blocks', [])
        except Exception:
            # fallback to raw text
            txt = page.get_text()
            segments['body'] += '\n' + txt
            continue
        for b in blocks:
            if b.get('type') != 0:
                continue
            for line in b.get('lines', []):
                line_text = ''.join([sp.get('text','') for sp in line.get('spans', [])]).strip()
                if not line_text:
                    continue
                # heading heuristics
                lt = line_text.strip()
                if len(lt) < 120 and (lt.isupper() or lt.endswith(':') or re.match(r'^[A-Z][A-Za-z\s]{2,}$', lt)):
                    key = lt.lower().rstrip(':').strip()
                    if 'experience' in key or 'employment' in key:
                        last_section = 'experience'
                    elif 'skill' in key:
                        last_section = 'skills'
                    elif 'education' in key:
                        last_section = 'education'
                    elif 'summary' in key or 'profile' in key or 'objective' in key:
                        last_section = 'summary'
                    else:
                        # unknown heading start a named section
                        last_section = re.sub(r'[^a-z0-9]+', '_', key)
                    segments[last_section] += '\n' + lt
                else:
                    segments[last_section] += '\n' + line_text
    # normalize
    for k in list(segments.keys()):
        segments[k] = normalize_text(segments[k])
    return dict(segments)

ONTOLOGY = {
    'pandas': ['python','data analysis','data science'],
    'numpy': ['python','data analysis'],
    'flask': ['python','web framework','backend'],
    'docker': ['devops','containerization'],
    'postgresql': ['sql','database'],
}

COMMON_SKILLS = list(set([k for k in ONTOLOGY.keys()] + [p for vals in ONTOLOGY.values() for p in vals]))

def expand_ontology(skills):
    expanded = set()
    for s in skills:
        expanded.add(s)
        for p in ONTOLOGY.get(s.lower(), []):
            expanded.add(p)
    return sorted(expanded)

def extract_skills_rule(text: str):
    if not text:
        return []
    lower = text.lower()
    found = set()
    for skill in COMMON_SKILLS:
        if re.search(r'\b'+re.escape(skill)+r'\b', lower):
            found.add(skill)
    return sorted(found)

def ner_extract_with_experience(resume_text: str):
    # Returns {'entities': [skill,...], 'skill_experience': {skill: years}}
    if not resume_text:
        return {'entities': [], 'skill_experience': {}}
    ner = None
    try:
        ner = get_ner_pipeline()
    except Exception:
        ner = None
    skills = []
    if ner:
        try:
            ents = ner(resume_text)
            for e in ents:
                txt = (e.get('word') or e.get('text') or '').lower()
                if txt:
                    skills.append(txt)
        except Exception:
            skills = []

    # fallback: rule-based extraction if NER not available
    if not skills:
        skills = extract_skills_rule(resume_text)

    # approximate experience linking by finding year ranges near tokens
    skill_exp = {}
    # find date-like spans
    date_spans = [(m.group(0), m.start()) for m in re.finditer(r'(19|20)\d{2}\s*[-–]\s*(present|(19|20)\d{2})', resume_text, flags=re.I)]
    for s in skills:
        idx = resume_text.lower().find(s)
        years = 0
        if idx != -1 and date_spans:
            # choose nearest span
            nearest = min(date_spans, key=lambda x: abs(x[1]-idx))
            span = nearest[0]
            m = re.search(r'(19|20)\d{2}', span)
            if m:
                start = int(m.group(0))
                m2 = re.search(r'(present|(19|20)\d{2})', span, flags=re.I)
                if m2:
                    if 'present' in m2.group(0).lower():
                        end = datetime.datetime.now().year
                    else:
                        end = int(re.search(r'(19|20)\d{2}', m2.group(0)).group(0))
                    years = max(0, end - start)
        skill_exp[s] = years
    return {'entities': sorted(set(skills)), 'skill_experience': skill_exp}

def tfidf_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(stop_words='english')
        mat = vec.fit_transform([a,b])
        sim = (mat * mat.T).A
        return float(sim[0,1])
    except Exception:
        return 0.0

def jaccard_similarity(a: str, b: str) -> float:
    """Compute lexical overlap using Jaccard similarity on normalized tokens."""
    if not a or not b:
        return 0.0
    try:
        tokens_a = set(re.findall(r"\b[a-z0-9+.#/-]{2,}\b", normalize_text(a)))
        tokens_b = set(re.findall(r"\b[a-z0-9+.#/-]{2,}\b", normalize_text(b)))
        if not tokens_a or not tokens_b:
            return 0.0
        return float(len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b)))
    except Exception:
        return 0.0

def embedding_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    try:
        model = get_embed_model()
        emb = model.encode([a,b], convert_to_tensor=True)
        from sentence_transformers import util
        return float(util.cos_sim(emb[0], emb[1]).item())
    except Exception:
        return 0.0

def cross_encoder_rerank(pairs):
    if not pairs:
        return []
    try:
        ce = get_cross_encoder()
        inputs = [(q,c) for q,c in pairs]
        scores = ce.predict(inputs)
        return list(scores)
    except Exception:
        return []

def keyword_stuffing_penalty(text: str, threshold=8.0) -> float:
    if not text:
        return 1.0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        tf = TfidfVectorizer(stop_words='english')
        mat = tf.fit_transform([text])
        freqs = np.asarray(mat.sum(axis=0)).ravel()
        if freqs.size == 0:
            return 1.0
        top = freqs.max()
        avg = freqs.mean() + 1e-9
        ratio = top/avg
        if ratio > threshold:
            penalty = max(0.2, 1.0 - (ratio - threshold) / ratio)
            return float(penalty)
        return 1.0
    except Exception:
        return 1.0

def hybrid_score(jd_text: str, resume_segment: str, weight_embed=0.7, weight_tfidf=0.3) -> float:
    jd = normalize_text(jd_text)
    seg = normalize_text(resume_segment)
    emb_sim = embedding_similarity(jd, seg)
    tfidf_sim = tfidf_similarity(jd, seg)
    score = weight_embed * emb_sim + weight_tfidf * tfidf_sim
    return float(score)

def score_breakdown(jd_text: str, resume_segment: str, weight_embed=0.7, weight_tfidf=0.3):
    """Return a structured set of scoring signals for a JD/resume pair."""
    jd = normalize_text(jd_text)
    seg = normalize_text(resume_segment)
    tfidf = tfidf_similarity(jd, seg)
    embed = embedding_similarity(jd, seg)
    jaccard = jaccard_similarity(jd, seg)
    hybrid = (weight_embed * embed) + (weight_tfidf * tfidf)
    return {
        'tfidf': float(tfidf),
        'embedding': float(embed),
        'jaccard': float(jaccard),
        'hybrid': float(hybrid),
    }

# Simple resume completeness (kept lightweight)
def calculate_resume_completeness(resume_text: str) -> int:
    if not resume_text:
        return 0
    checks = {
        'summary': ['summary','objective','about'],
        'experience': ['experience','work','employment','projects'],
        'education': ['education','degree','university','graduat'],
        'skills': ['skills','technical'],
        'contact': ['email','phone','linkedin','github']
    }
    lower = resume_text.lower()
    found = 0
    for k, kws in checks.items():
        if any(kw in lower for kw in kws):
            found += 1
    section_score = (found / len(checks)) * 40
    word_count = len(resume_text.split())
    length_score = min((word_count / 300) * 30, 30)
    bullets = resume_text.count('-') + resume_text.count('•') + resume_text.count('*')
    format_score = min((bullets / 10) * 20, 20)
    total = section_score + length_score + format_score
    return int(min(round(total), 100))
