import os
import re
import math
import html
from datetime import datetime
from urllib.parse import urlparse, quote_plus

import requests
import streamlit as st

try:
    import feedparser
except ImportError:
    feedparser = None

try:
    import spacy
except ImportError:
    spacy = None

# ============================================================
# TrustLens - Streamlit MVP
# Intelligent AI System for Detecting Unreliable Digital Information
# ============================================================

st.set_page_config(
    page_title="TrustLens",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Configuration
# -----------------------------
APP_NAME = "TrustLens"
REQUEST_TIMEOUT = 12

STATUS_WEIGHTS = {
    "SUPPORTED": 1.00,
    "PARTIALLY_SUPPORTED": 0.65,
    "CONTRADICTED": 0.00,
    "INSUFFICIENT_EVIDENCE": 0.45,
    "OUTDATED": 0.25,
    "OPINION": 0.70,
    "UNVERIFIABLE": 0.40,
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were",
    "to", "of", "in", "on", "for", "with", "by", "from", "as", "at",
    "that", "this", "it", "its", "be", "has", "have", "had", "will",
    "can", "may", "more", "than", "into", "their", "they", "them",
    "we", "you", "he", "she", "his", "her", "not", "no", "also",
    "about", "after", "before", "over", "under", "during", "recent",
}

MANIPULATION_PATTERNS = {
    "Clickbait": [
        r"\byou won't believe\b", r"\bshocking\b", r"\bwhat happens next\b",
        r"\bmust see\b", r"\bviral\b",
    ],
    "Fear-based language": [
        r"\bterrifying\b", r"\bdeadly\b", r"\bdisaster\b", r"\bpanic\b",
        r"\bdanger\b", r"\bthreat\b",
    ],
    "Absolute certainty": [
        r"\b100%\b", r"\balways\b", r"\bnever\b", r"\bproven\b",
        r"\bguaranteed\b", r"\bdefinitely\b", r"\bno doubt\b",
    ],
    "Urgency": [
        r"\bact now\b", r"\bbreaking\b", r"\bimmediately\b", r"\bright now\b",
        r"\blast chance\b",
    ],
    "Conspiracy-style framing": [
        r"\bthey don't want you to know\b", r"\bhidden truth\b",
        r"\bcover[- ]?up\b", r"\bsecret agenda\b",
    ],
}

CONTRADICTION_TERMS = {
    "not", "no", "false", "incorrect", "disproves", "contradicts",
    "unlikely", "insufficient", "does not support", "no evidence",
    "cannot conclude", "failed to show",
}

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
.main-title {
    font-size: 3rem;
    font-weight: 800;
    margin-bottom: 0;
}
.subtitle {
    color: #666;
    font-size: 1.05rem;
    margin-bottom: 1.5rem;
}
.score {
    font-size: 3rem;
    font-weight: 800;
}
.card {
    padding: 1rem 1.2rem;
    border: 1px solid #ddd;
    border-radius: 14px;
    margin-bottom: 0.8rem;
    background: #fff;
}
.small {
    color: #666;
    font-size: 0.9rem;
}
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.82rem;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Utility functions
# -----------------------------
def clean_text(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str):
    words = re.findall(r"[A-Za-z][A-Za-z'-]{2,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def overlap_score(a: str, b: str) -> float:
    x, y = tokenize(a), tokenize(b)
    if not x or not y:
        return 0.0
    return len(x & y) / max(1, len(x))


def classify_claim(claim: str) -> str:
    c = claim.lower().strip()
    if "?" in c:
        return "OPINION"
    opinion_markers = [
        "i think", "i believe", "in my opinion", "should", "best",
        "worst", "beautiful", "amazing", "terrible",
    ]
    if any(x in c for x in opinion_markers):
        return "OPINION"
    prediction_markers = ["will", "could", "might", "may", "expected to", "likely to"]
    if any(x in c for x in prediction_markers):
        return "PREDICTION"
    return "FACTUAL"


def extract_claims(text: str):
    text = clean_text(text)
    if not text:
        return []

    # Prefer spaCy sentence segmentation when available.
    sentences = []
    if spacy:
        try:
            nlp = spacy.blank("en")
            nlp.add_pipe("sentencizer")
            doc = nlp(text)
            sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
        except Exception:
            sentences = []

    if not sentences:
        sentences = re.split(r"(?<=[.!?])\s+", text)

    claims = []
    for sentence in sentences:
        sentence = sentence.strip(" -•\n\t")
        if len(sentence.split()) < 4:
            continue
        claim_type = classify_claim(sentence)
        if claim_type in {"FACTUAL", "PREDICTION"}:
            claims.append(sentence)

    # Avoid duplicate claims.
    seen = set()
    unique = []
    for c in claims:
        key = c.lower()
        if key not in seen:
            unique.append(c)
            seen.add(key)

    return unique[:12]


def analyze_manipulation(text: str):
    findings = []
    lowered = text.lower()

    for label, patterns in MANIPULATION_PATTERNS.items():
        matches = []
        for pattern in patterns:
            matches.extend(re.findall(pattern, lowered))
        if matches:
            findings.append({
                "indicator": label,
                "count": len(matches),
            })

    caps_words = re.findall(r"\b[A-Z]{4,}\b", text)
    if len(caps_words) >= 3:
        findings.append({
            "indicator": "Excessive capitalization",
            "count": len(caps_words),
        })

    exclamations = text.count("!")
    if exclamations >= 3:
        findings.append({
            "indicator": "Excessive exclamation / emotional emphasis",
            "count": exclamations,
        })

    word_count = max(1, len(text.split()))
    score = min(100, round(
        sum(min(10, x["count"] * 8) for x in findings)
        + (8 if exclamations >= 3 else 0)
        + (8 if len(caps_words) >= 3 else 0)
    ))
    return findings, score


def detect_missing_context(text: str, claims):
    issues = []
    lower = text.lower()

    if not re.search(r"\b(19|20)\d{2}\b", text):
        issues.append("No clear publication/study year was detected.")

    if "%" in text and not re.search(r"\b\d+\s*(people|participants|cases|samples|patients)\b", lower):
        issues.append("A percentage/statistic appears without an obvious denominator or sample size.")

    causal_terms = ["causes", "caused", "leads to", "results in", "prevents", "proves"]
    correlation_terms = ["associated", "linked", "correlated", "related"]
    if any(x in lower for x in causal_terms) and not any(x in lower for x in correlation_terms):
        issues.append("A causal relationship may be asserted without visible discussion of study design or limitations.")

    if any(x in lower for x in ["study", "research", "scientists", "survey", "report"]) and not re.search(r"\b(19|20)\d{2}\b", text):
        issues.append("A study/research reference is present, but its date is not stated.")

    if len(claims) >= 4 and len(text.split()) < 80:
        issues.append("Several claims are packed into a short passage; supporting context may be limited.")

    return issues


def detect_internal_contradictions(claims):
    contradictions = []
    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            a, b = claims[i].lower(), claims[j].lower()
            a_neg = any(term in a for term in CONTRADICTION_TERMS)
            b_neg = any(term in b for term in CONTRADICTION_TERMS)

            # Simple heuristic: strong lexical overlap plus opposite polarity.
            overlap = overlap_score(a, b)
            if overlap >= 0.35 and a_neg != b_neg:
                contradictions.append({
                    "claim_a": claims[i],
                    "claim_b": claims[j],
                    "reason": "The claims share substantial wording but appear to use opposite polarity.",
                })
    return contradictions


def parse_date(text: str):
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", text)
    if not years:
        return None
    try:
        return max(int(y) for y in years)
    except ValueError:
        return None


def freshness_status(text: str):
    year = parse_date(text)
    if not year:
        return "Date unavailable", None
    current_year = datetime.now().year
    age = current_year - year
    if age <= 2:
        return "Current", year
    if age <= 5:
        return "Potentially outdated", year
    return "Outdated", year


def source_credibility(url: str, evidence_count: int):
    if not url:
        return 50, ["Source identity unavailable."]

    host = urlparse(url).netloc.lower()
    score = 50
    reasons = []

    if host.endswith(".gov") or ".gov." in host:
        score += 25
        reasons.append("Government domain.")
    elif host.endswith(".edu") or ".edu." in host:
        score += 22
        reasons.append("Educational domain.")
    elif host.endswith(".org") or ".org." in host:
        score += 10
        reasons.append("Organization/nonprofit-style domain.")
    elif host.endswith(".com"):
        score += 3
        reasons.append("Commercial domain; domain type alone is not evidence of reliability.")

    if evidence_count:
        score += min(12, evidence_count * 3)
        reasons.append("The page was reachable and could be compared with retrieved evidence.")
    else:
        reasons.append("No independent evidence was retrieved.")

    score = max(0, min(100, score))
    return score, reasons


def google_news_rss(query: str, max_items=6):
    """Evidence retrieval using Google News RSS. This is a retrieval layer, not proof."""
    if not feedparser:
        return []

    url = "https://news.google.com/rss/search?q=" + quote_plus(query) + "&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        feed = feedparser.parse(url)
        results = []
        for entry in feed.entries[:max_items]:
            results.append({
                "title": clean_text(entry.get("title", "")),
                "url": entry.get("link", ""),
                "published": clean_text(entry.get("published", "")),
                "summary": clean_text(entry.get("summary", "")),
                "source": clean_text(entry.get("source", {}).get("title", "")) if hasattr(entry.get("source", {}), "get") else "",
            })
        return results
    except Exception:
        return []


def retrieve_evidence(claim: str):
    results = google_news_rss(claim, max_items=6)
    evidence = []

    for r in results:
        text = f"{r['title']} {r['summary']}"
        rel = overlap_score(claim, text)
        lowered = text.lower()
        contradict = any(term in lowered for term in CONTRADICTION_TERMS)

        if rel >= 0.08:
            relationship = "CONTRADICTS" if contradict else "POTENTIALLY_SUPPORTS"
            strength = "MODERATE" if rel >= 0.25 else "WEAK"
            evidence.append({
                **r,
                "relevance": round(rel * 100, 1),
                "relationship": relationship,
                "strength": strength,
            })

    evidence.sort(key=lambda x: x["relevance"], reverse=True)
    return evidence[:5]


def verify_claim(claim: str, evidence):
    if not evidence:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "strength": "INSUFFICIENT",
            "confidence": 35,
            "explanation": "No sufficiently relevant retrieved evidence was available in the current retrieval layer.",
        }

    support = [e for e in evidence if e["relationship"] == "POTENTIALLY_SUPPORTS"]
    contradiction = [e for e in evidence if e["relationship"] == "CONTRADICTS"]

    if contradiction and not support:
        return {
            "status": "CONTRADICTED",
            "strength": "MODERATE",
            "confidence": 70,
            "explanation": "Retrieved material contains language that conflicts with the claim.",
        }

    if support and contradiction:
        return {
            "status": "PARTIALLY_SUPPORTED",
            "strength": "MODERATE",
            "confidence": 55,
            "explanation": "Retrieved material is mixed; some evidence appears relevant while other material conflicts or does not establish the claim.",
        }

    if support:
        best = max(e["relevance"] for e in support)
        strength = "STRONG" if best >= 40 else "MODERATE" if best >= 25 else "WEAK"
        return {
            "status": "SUPPORTED",
            "strength": strength,
            "confidence": min(80, round(40 + best)),
            "explanation": "Retrieved sources contain relevant information consistent with the claim; relevance is not the same as proof.",
        }

    return {
        "status": "INSUFFICIENT_EVIDENCE",
        "strength": "INSUFFICIENT",
        "confidence": 35,
        "explanation": "Retrieved items were not sufficiently direct to support or contradict the claim.",
    }


def calculate_trust_score(claim_results, source_score, manipulation_score, missing_context_count, contradiction_count, freshness):
    if claim_results:
        claim_component = sum(
            STATUS_WEIGHTS.get(x["verification"]["status"], 0.4)
            for x in claim_results
        ) / len(claim_results) * 100
    else:
        claim_component = 50

    score = (
        claim_component * 0.45
        + source_score * 0.20
        + (100 - manipulation_score) * 0.10
        + max(0, 100 - missing_context_count * 12) * 0.10
        + max(0, 100 - contradiction_count * 18) * 0.10
        + {"Current": 100, "Potentially outdated": 65, "Outdated": 30, "Date unavailable": 55}.get(freshness, 55) * 0.05
    )
    return max(0, min(100, round(score)))


def verdict_for_score(score):
    if score >= 90:
        return "Highly Reliable"
    if score >= 75:
        return "Generally Reliable"
    if score >= 50:
        return "Uncertain / Needs Context"
    if score >= 25:
        return "Suspicious"
    return "High Concern"


def risk_level(score, manipulation_score, missing_context_count):
    concern = (100 - score) + manipulation_score * 0.35 + missing_context_count * 7
    if concern >= 110:
        return "CRITICAL"
    if concern >= 75:
        return "HIGH"
    if concern >= 45:
        return "MODERATE"
    return "LOW"


def reconstruct_claim(claim, verification, missing_context):
    status = verification["status"]
    if status == "CONTRADICTED":
        lead = "The available retrieved evidence conflicts with the original wording."
    elif status == "PARTIALLY_SUPPORTED":
        lead = "The available evidence provides some support, but the original wording appears stronger than the evidence allows."
    elif status == "SUPPORTED":
        lead = "The retrieved evidence is broadly consistent with the claim, although this analysis is not proof of truth."
    else:
        lead = "The available evidence is insufficient to make a strong determination."

    context = " ".join(missing_context) if missing_context else "No major missing-context signal was detected by the current rules."

    return f"{lead} {claim} A more cautious version is: \"Available information suggests this claim may be true, but confidence depends on the quality, relevance, and completeness of the underlying evidence.\" Missing context: {context}"


def analyze_text(text: str, source_url: str = ""):
    text = clean_text(text)
    claims = extract_claims(text)
    manipulation_findings, manipulation_score = analyze_manipulation(text)
    missing_context = detect_missing_context(text, claims)
    internal_contradictions = detect_internal_contradictions(claims)
    freshness, year = freshness_status(text)

    claim_results = []
    all_evidence = []

    for claim in claims:
        evidence = retrieve_evidence(claim)
        verification = verify_claim(claim, evidence)
        claim_results.append({
            "claim": claim,
            "type": classify_claim(claim),
            "evidence": evidence,
            "verification": verification,
        })
        all_evidence.extend(evidence)

    src_score, src_reasons = source_credibility(source_url, len(all_evidence))
    score = calculate_trust_score(
        claim_results,
        src_score,
        manipulation_score,
        len(missing_context),
        len(internal_contradictions),
        freshness,
    )

    return {
        "text": text,
        "claims": claims,
        "claim_results": claim_results,
        "manipulation_findings": manipulation_findings,
        "manipulation_score": manipulation_score,
        "missing_context": missing_context,
        "internal_contradictions": internal_contradictions,
        "freshness": freshness,
        "year": year,
        "source_url": source_url,
        "source_score": src_score,
        "source_reasons": src_reasons,
        "trust_score": score,
        "verdict": verdict_for_score(score),
        "risk": risk_level(score, manipulation_score, len(missing_context)),
    }


def extract_url_text(url: str):
    headers = {"User-Agent": "TrustLens/1.0 (educational research MVP)"}
    response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()

    raw = response.text
    # Basic HTML-to-text extraction. For complex pages, a dedicated readability
    # parser can be added later.
    raw = re.sub(r"<script\b[^>]*>.*?</script>", " ", raw, flags=re.I | re.S)
    raw = re.sub(r"<style\b[^>]*>.*?</style>", " ", raw, flags=re.I | re.S)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return clean_text(raw)


def compare_texts(text_a: str, text_b: str):
    claims_a = extract_claims(text_a)
    claims_b = extract_claims(text_b)

    shared = []
    conflicting = []

    for a in claims_a:
        best = 0
        best_b = None
        for b in claims_b:
            s = overlap_score(a, b)
            if s > best:
                best = s
                best_b = b
        if best >= 0.35 and best_b:
            shared.append((a, best_b, round(best * 100, 1)))

    for a in claims_a:
        for b in claims_b:
            s = overlap_score(a, b)
            if s >= 0.35:
                a_neg = any(t in a.lower() for t in CONTRADICTION_TERMS)
                b_neg = any(t in b.lower() for t in CONTRADICTION_TERMS)
                if a_neg != b_neg:
                    conflicting.append((a, b, round(s * 100, 1)))

    return {
        "claims_a": claims_a,
        "claims_b": claims_b,
        "shared": shared,
        "conflicting": conflicting,
    }


def display_evidence(evidence):
    if not evidence:
        st.info("Insufficient reliable evidence found in the current retrieval layer.")
        return

    for e in evidence:
        with st.expander(f"{e['relationship']} — {e['title']}"):
            st.write(f"**Source:** {e.get('source') or 'Unknown'}")
            st.write(f"**Published:** {e.get('published') or 'Date unavailable'}")
            st.write(f"**Relevance:** {e['relevance']}%")
            st.write(f"**Evidence strength:** {e['strength']}")
            st.write(e.get("summary") or "No summary available.")
            if e.get("url"):
                st.markdown(f"[Open source]({e['url']})")


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("TrustLens")
    st.caption("Explainable digital information reliability analysis")
    st.divider()
    st.write("### Analysis pipeline")
    st.write("1. Extract claims")
    st.write("2. Retrieve evidence")
    st.write("3. Verify claims")
    st.write("4. Analyze source")
    st.write("5. Detect contradictions")
    st.write("6. Detect missing context")
    st.write("7. Analyze manipulation")
    st.write("8. Calculate Trust Score")
    st.write("9. Reconstruct problematic claims")
    st.divider()
    st.caption("MVP note: retrieval and linguistic scoring use transparent heuristics. They are not a substitute for professional fact-checking.")

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">🔎 TrustLens</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Intelligent AI System for Detecting Unreliable Digital Information</div>',
    unsafe_allow_html=True,
)

tabs = st.tabs(["Analyze", "Compare", "About"])

# ============================================================
# ANALYZE
# ============================================================
with tabs[0]:
    st.subheader("Submit information")

    input_mode = st.radio(
        "Input type",
        ["Plain Text", "URL", "Text Document"],
        horizontal=True,
    )

    source_url = ""
    text = ""

    if input_mode == "Plain Text":
        text = st.text_area(
            "Paste the information you want to analyze",
            height=220,
            placeholder="Paste an article, claim, social-media post, or paragraph...",
        )

    elif input_mode == "URL":
        source_url = st.text_input("Public webpage URL", placeholder="https://example.com/article")
        if source_url and st.button("Retrieve webpage text"):
            try:
                st.session_state["url_text"] = extract_url_text(source_url)
                st.success("Webpage text retrieved.")
            except Exception as exc:
                st.error(f"Could not retrieve the webpage: {exc}")
        text = st.session_state.get("url_text", "")
        if text:
            with st.expander("Retrieved text preview"):
                st.write(text[:10000])

    else:
        uploaded = st.file_uploader(
            "Upload a text-based document",
            type=["txt", "md", "csv"],
        )
        if uploaded:
            try:
                text = uploaded.read().decode("utf-8", errors="ignore")
                st.success(f"Loaded {uploaded.name}")
            except Exception as exc:
                st.error(f"Could not read the document: {exc}")

    if st.button("🔍 Analyze with TrustLens", type="primary", use_container_width=True):
        if not text.strip():
            st.warning("Please provide text, a URL with retrievable content, or a document.")
        else:
            with st.spinner("Analyzing claims, evidence, context, and language signals..."):
                try:
                    st.session_state["analysis"] = analyze_text(text, source_url)
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

    result = st.session_state.get("analysis")

    if result:
        st.divider()
        st.subheader("TrustLens Analysis")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Overall Trust Score", f"{result['trust_score']}/100")
        with c2:
            st.metric("Verdict", result["verdict"])
        with c3:
            st.metric("Risk Level", result["risk"])

        st.progress(result["trust_score"] / 100)

        st.info(
            "TrustLens does not present its prediction as absolute truth. "
            "The assessment depends on retrieved evidence, source signals, "
            "language patterns, and missing-context heuristics."
        )

        # Claim Analysis
        st.header("1. Claim Analysis")
        if not result["claim_results"]:
            st.warning("No clear factual/predictive claims were extracted.")
        else:
            for idx, item in enumerate(result["claim_results"], 1):
                v = item["verification"]
                with st.expander(f"Claim {idx}: {item['claim']}", expanded=(idx == 1)):
                    st.write(f"**Type:** {item['type']}")
                    st.write(f"**Status:** {v['status']}")
                    st.write(f"**Evidence strength:** {v['strength']}")
                    st.write(f"**Confidence:** {v['confidence']}%")
                    st.write(f"**Explanation:** {v['explanation']}")

                    st.markdown("**Evidence Chain**")
                    st.write("Claim → Retrieved Evidence → Relationship → Verdict")
                    display_evidence(item["evidence"])

                    st.markdown("**Truth Reconstruction**")
                    st.write(
                        reconstruct_claim(
                            item["claim"],
                            v,
                            result["missing_context"],
                        )
                    )

                    st.markdown("**What Would Change the Verdict?**")
                    st.write(
                        "A stronger assessment would require higher-quality, direct evidence "
                        "from transparent primary research or multiple independent reliable sources."
                    )

        # Source
        st.header("2. Source Credibility")
        st.metric("Source Credibility Score", f"{result['source_score']}/100")
        for reason in result["source_reasons"]:
            st.write("• " + reason)

        # Contradictions
        st.header("3. Contradictions")
        if result["internal_contradictions"]:
            for item in result["internal_contradictions"]:
                st.warning(
                    f"**Detected contradiction**\n\n"
                    f"Claim A: {item['claim_a']}\n\n"
                    f"Claim B: {item['claim_b']}\n\n"
                    f"{item['reason']}"
                )
        else:
            st.success("No obvious internal contradiction was detected by the current heuristic.")

        # Missing context
        st.header("4. Missing Context")
        if result["missing_context"]:
            for issue in result["missing_context"]:
                st.warning("• " + issue)
        else:
            st.success("No major missing-context signal was detected.")

        # Manipulation
        st.header("5. Manipulation & Language Signals")
        st.metric("Manipulation Indicator Score", f"{result['manipulation_score']}/100")
        if result["manipulation_findings"]:
            for item in result["manipulation_findings"]:
                st.write(f"• **{item['indicator']}** — {item['count']} signal(s)")
        else:
            st.success("No strong manipulation-language signal was detected.")

        st.caption(
            "Manipulation indicators are linguistic signals, not proof that information is false."
        )

        # Freshness
        st.header("6. Information Freshness")
        st.write(f"**Status:** {result['freshness']}")
        if result["year"]:
            st.write(f"Detected year: {result['year']}")

        # Explanation
        st.header("7. Why TrustLens Reached This Assessment")
        reasons = []
        if any(x["verification"]["status"] == "CONTRADICTED" for x in result["claim_results"]):
            reasons.append("At least one important claim has retrieved material that conflicts with it.")
        if any(x["verification"]["status"] == "INSUFFICIENT_EVIDENCE" for x in result["claim_results"]):
            reasons.append("Some claims lack sufficiently direct retrieved evidence.")
        if result["missing_context"]:
            reasons.append("Important contextual information may be missing.")
        if result["manipulation_score"] >= 30:
            reasons.append("The text contains several linguistic manipulation indicators.")
        if result["freshness"] in {"Potentially outdated", "Outdated"}:
            reasons.append("The information may no longer be current.")
        if not reasons:
            reasons.append("The available signals are broadly consistent, but this is still an AI-assisted assessment rather than proof of truth.")

        for reason in reasons:
            st.write("1. " + reason)

# ============================================================
# COMPARE
# ============================================================
with tabs[1]:
    st.subheader("Comparison Mode")
    col_a, col_b = st.columns(2)

    with col_a:
        text_a = st.text_area("Article / Information A", height=260, key="compare_a")

    with col_b:
        text_b = st.text_area("Article / Information B", height=260, key="compare_b")

    if st.button("Compare Information", type="primary"):
        if not text_a.strip() or not text_b.strip():
            st.warning("Provide both pieces of information.")
        else:
            comparison = compare_texts(text_a, text_b)

            st.write(f"**Claims extracted from A:** {len(comparison['claims_a'])}")
            st.write(f"**Claims extracted from B:** {len(comparison['claims_b'])}")

            st.header("Shared Claims")
            if comparison["shared"]:
                for a, b, score in comparison["shared"]:
                    st.write(f"**A:** {a}")
                    st.write(f"**B:** {b}")
                    st.caption(f"Lexical similarity: {score}%")
                    st.divider()
            else:
                st.info("No strongly shared claims detected.")

            st.header("Potentially Conflicting Claims")
            if comparison["conflicting"]:
                for a, b, score in comparison["conflicting"]:
                    st.warning(f"**A:** {a}\n\n**B:** {b}\n\nSimilarity: {score}%")
            else:
                st.success("No obvious conflicting claims detected by the current heuristic.")

# ============================================================
# ABOUT
# ============================================================
with tabs[2]:
    st.subheader("About TrustLens")
    st.write(
        "TrustLens is designed as an explainable digital-information reliability "
        "analysis system. It is intentionally different from a simple fake/real classifier."
    )
    st.markdown("""
### Signature capabilities

**1. Evidence Chain**  
Claim → Evidence → Relationship → Verdict

**2. Missing Context Detection**  
Identifies information that may be technically true but misleading because important context is absent.

**3. Truth Reconstruction**  
Produces a cautious, evidence-aware reformulation instead of simply labeling a claim.

**4. What Would Change the Verdict?**  
Explains what additional evidence would increase confidence.

### Important limitation

This Streamlit MVP uses transparent heuristics and a modular retrieval layer. It should not be treated as a definitive fact-checking authority. For high-stakes medical, legal, financial, safety, or reputational decisions, users should independently verify evidence with qualified professionals and primary sources.
""")
