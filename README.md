# TrustLens — Streamlit MVP

TrustLens is an explainable AI-inspired digital information reliability analysis system.

## 1. Requirements

- Python 3.10 or newer
- VS Code
- Internet connection for URL retrieval and evidence retrieval

## 2. Create the project

Create a folder named `trustlens` and place:

- `app.py`
- `requirements.txt`

inside it.

## 3. Create a virtual environment

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install dependencies

```bash
pip install -r requirements.txt
```

## 5. Run

```bash
streamlit run app.py
```

The browser should open the TrustLens interface.

## 6. Features included

- Plain-text analysis
- URL text retrieval
- TXT/MD/CSV upload
- Claim extraction
- Claim classification
- Evidence retrieval through Google News RSS
- Claim verification
- Evidence Chain
- Source credibility score
- Internal contradiction detection
- Missing-context detection
- Manipulation-language indicators
- Information freshness
- Trust Score 0–100
- Risk level
- Explainable result
- Truth Reconstruction
- What Would Change the Verdict?
- Comparison Mode

## 7. Important MVP limitation

This version deliberately uses transparent heuristics so it can run locally without requiring a paid AI API.

The retrieval layer does not prove that a claim is true. Search results are treated as evidence candidates and scored for relevance.

The project should not claim measured ML accuracy unless the system is later trained/evaluated on a real dataset.

## 8. Recommended next development stages

1. Replace heuristic claim extraction with a stronger NLP model.
2. Add transformer-based Natural Language Inference.
3. Add a reliable evidence-search provider.
4. Add source metadata and source-history analysis.
5. Add PostgreSQL persistence.
6. Add vector semantic retrieval.
7. Add a calibrated Trust Score model.
8. Add automated evaluation datasets and metrics.
9. Add authentication and rate limiting for deployment.

## 9. Responsible AI

TrustLens should use uncertainty-aware language such as:

- Likely reliable
- Potentially misleading
- Insufficient evidence
- Likely unreliable
- High concern

Never fabricate sources, citations, studies, evidence, or model accuracy.
