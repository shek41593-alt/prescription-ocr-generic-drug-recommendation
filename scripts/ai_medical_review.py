"""
AI Medical Review Module — Phase 11
====================================

Provides controlled external AI assistance for uncertain OCR
medicine name correction. This module:

  - Supports pluggable AI providers via environment variables
  - NEVER invents medical information
  - NEVER prescribes or recommends medicines
  - ONLY helps identify/correct text already in the OCR evidence
  - Falls back safely when AI is unavailable
  - Caches identical OCR requests for cost control
  - Filters PII before sending to external AI

ENVIRONMENT VARIABLES:
  AI_API_KEY    — API key for the external AI provider
  AI_PROVIDER   — Provider name: "gemini", "openai", "anthropic"
  AI_MODEL      — Model identifier (e.g. "gemini-2.0-flash")

SAFETY:
  If credentials are unavailable, status = NOT_CONFIGURED.
  The pipeline continues safely using local matching only.
"""

import os
import re
import json
import hashlib
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

# ============================================================
# CONFIGURATION
# ============================================================

AI_API_KEY = os.environ.get("AI_API_KEY", "")
AI_PROVIDER = os.environ.get("AI_PROVIDER", "").lower()
AI_MODEL = os.environ.get("AI_MODEL", "")

AI_ACCEPT_THRESHOLD = 0.90
AI_REVIEW_THRESHOLD = 0.75

# ============================================================
# PII FILTERING (Step 14)
# ============================================================

PII_PATTERNS = [
    re.compile(r'\b\d{10}\b'),                        # phone numbers
    re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),  # email
    re.compile(r'\b\d{4}[-/]\d{2}[-/]\d{2}\b'),       # dates YYYY-MM-DD
    re.compile(r'\b\d{2}[-/]\d{2}[-/]\d{4}\b'),       # dates DD/MM/YYYY
    re.compile(r'(?i)\b(?:mr|mrs|ms|miss|master)\.\s+\w+(?:\s+\w+)*'),  # salutations
    re.compile(r'(?i)\b(?:patient|name|address|phone|mobile|email)\s*[:=]\s*\S+'),
]

NON_MEDICINE_MARKERS = [
    re.compile(r'(?i)\b(hospital|clinic|medical\s*college|university)\b'),
    re.compile(r'(?i)\b(dr\.?|doctor|physician|consultant)\b'),
    re.compile(r'(?i)\b(outpatient|inpatient|datasheet|department)\b'),
    re.compile(r'(?i)\b(sunday|monday|tuesday|wednesday|thursday|friday|saturday)\b'),
    re.compile(r'(?i)\b(holiday|closed|timing|hours)\b'),
    re.compile(r'(?i)\b(clinical\s*notes|advice|investigation)\b'),
    re.compile(r'(?i)\b(health\s*consultant|appointment|forapointment)\b'),
    re.compile(r'^[A-Z]{0,2}\d{3,}$', re.IGNORECASE),
]


def filter_pii(text):
    """Remove PII from text before sending to external AI."""
    if not isinstance(text, str):
        return str(text)
    filtered = text
    for pat in PII_PATTERNS:
        filtered = pat.sub("[REDACTED]", filtered)
    return filtered


def is_non_medicine_text(text, medicine_likelihood=0.5):
    """Check if text is clearly non-medicine (should NOT be sent to AI)."""
    if medicine_likelihood < 0.5:
        return True
    if isinstance(text, str):
        for pat in NON_MEDICINE_MARKERS:
            if pat.search(text):
                return True
    return False


# ============================================================
# AI AVAILABILITY CHECK
# ============================================================

def check_ai_availability():
    """
    Check if AI credentials are configured.
    Returns (available: bool, status: str, details: str).
    """
    if not AI_API_KEY:
        return False, "NOT_CONFIGURED", "AI_API_KEY environment variable not set"
    if not AI_PROVIDER:
        return False, "NOT_CONFIGURED", "AI_PROVIDER environment variable not set"
    
    supported_providers = ["gemini", "openai", "anthropic"]
    if AI_PROVIDER not in supported_providers:
        return False, "NOT_CONFIGURED", f"Unsupported provider: {AI_PROVIDER}"
    
    return True, "CONFIGURED", f"Provider: {AI_PROVIDER}, Model: {AI_MODEL or 'default'}"


# ============================================================
# AI PROMPT (Step 5)
# ============================================================

def build_review_prompt(ocr_text, candidates, phase10_fields):
    """
    Build a structured AI review prompt.
    
    SAFETY: Only sends anonymized OCR evidence and candidate list.
    Does NOT send patient data.
    """
    # Filter PII from OCR text
    safe_ocr = filter_pii(ocr_text)
    
    # Build candidate list
    cand_lines = []
    for i, c in enumerate(candidates[:5], 1):
        name = c.get("name", "Unknown")
        score = c.get("score", 0.0)
        agreement = c.get("dataset_agreement", 0)
        cand_lines.append(f"{i}. {name} — score: {score:.4f}, dataset agreement: {agreement}/3")
    
    candidates_str = "\n".join(cand_lines) if cand_lines else "No candidates available"
    
    # Phase 10 extracted fields
    strength = phase10_fields.get("strength", "Not detected")
    dosage = phase10_fields.get("dosage", "Not detected")
    frequency = phase10_fields.get("frequency", "Not detected")
    duration = phase10_fields.get("duration", "Not detected")
    quantity = phase10_fields.get("quantity", "Not detected")
    
    prompt = f"""You are an OCR text correction assistant for handwritten medical prescriptions.

TASK: Identify which candidate medicine name most plausibly represents the OCR text below.

RULES:
1. You MUST select from the supplied candidates ONLY.
2. Do NOT invent a medicine name not in the candidate list.
3. Do NOT prescribe, recommend, or suggest medicines.
4. Do NOT invent dosage, frequency, duration, or strength.
5. If no candidate is sufficiently supported by the OCR evidence, return "HUMAN_REVIEW_REQUIRED".
6. Consider OCR errors: character substitution, spacing errors, partial characters.
7. Return ONLY valid JSON. No other text.

OCR TEXT:
{safe_ocr}

CANDIDATES:
{candidates_str}

EXTRACTED FIELDS (from OCR only):
Strength: {strength}
Dosage: {dosage}
Frequency: {frequency}
Duration: {duration}
Quantity: {quantity}

RESPOND WITH THIS EXACT JSON STRUCTURE:
{{
    "selected_medicine": "<candidate name or HUMAN_REVIEW_REQUIRED>",
    "confidence": <0.0 to 1.0>,
    "decision": "<ACCEPT or REVIEW or REJECT>",
    "reason": "<brief explanation>",
    "evidence": "<OCR text that supports this>",
    "medical_information_added": false
}}"""
    
    return prompt


# ============================================================
# AI RESPONSE PARSING (Step 6)
# ============================================================

def parse_ai_response(response_text, candidates):
    """
    Parse and validate AI response JSON.
    
    Returns validated dict or error fallback.
    """
    if not response_text:
        return _ai_error_response("Empty AI response")
    
    # Try to extract JSON from response
    try:
        # Try direct parse first
        result = json.loads(response_text)
    except json.JSONDecodeError:
        # Try to find JSON block in response
        json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            try:
                result = json.loads(json_match.group())
            except json.JSONDecodeError:
                return _ai_error_response("Invalid JSON in AI response")
        else:
            return _ai_error_response("No JSON found in AI response")
    
    # Validate required fields
    required = ["selected_medicine", "confidence", "decision"]
    for field in required:
        if field not in result:
            return _ai_error_response(f"Missing field: {field}")
    
    # Validate decision
    valid_decisions = {"ACCEPT", "REVIEW", "REJECT"}
    decision = str(result.get("decision", "")).upper()
    if decision not in valid_decisions:
        result["decision"] = "REVIEW"
    else:
        result["decision"] = decision
    
    # Validate confidence
    try:
        conf = float(result["confidence"])
        result["confidence"] = max(0.0, min(1.0, conf))
    except (TypeError, ValueError):
        result["confidence"] = 0.0
    
    # Validate selected medicine is in candidate list (or HUMAN_REVIEW_REQUIRED)
    selected = str(result.get("selected_medicine", ""))
    candidate_names = {c.get("name", "").lower() for c in candidates}
    
    if selected.upper() == "HUMAN_REVIEW_REQUIRED":
        result["decision"] = "REVIEW"
        result["selected_medicine"] = "HUMAN_REVIEW_REQUIRED"
    elif selected.lower() not in candidate_names:
        # AI returned a medicine NOT in the candidate list — reject
        result["decision"] = "REVIEW"
        result["reason"] = f"AI suggested '{selected}' which is not in candidate list"
        result["selected_medicine"] = "HUMAN_REVIEW_REQUIRED"
    
    # Safety: ensure medical_information_added is false
    if result.get("medical_information_added", False):
        result["decision"] = "REVIEW"
        result["reason"] = "AI indicated it added medical information — flagged for review"
    
    result.setdefault("reason", "")
    result.setdefault("evidence", "")
    result.setdefault("medical_information_added", False)
    
    return result


def _ai_error_response(reason):
    """Return a safe fallback response on AI error."""
    return {
        "selected_medicine": "HUMAN_REVIEW_REQUIRED",
        "confidence": 0.0,
        "decision": "REVIEW",
        "reason": f"AI error: {reason}",
        "evidence": "",
        "medical_information_added": False,
        "error": True,
    }


# ============================================================
# AI PROVIDER CALLS
# ============================================================

def _call_gemini(prompt):
    """Call Google Gemini API."""
    try:
        import google.generativeai as genai
        genai.configure(api_key=AI_API_KEY)
        model = genai.GenerativeModel(AI_MODEL or "gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text
    except ImportError:
        return None
    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return None


def _call_openai(prompt):
    """Call OpenAI API."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=AI_API_KEY)
        response = client.chat.completions.create(
            model=AI_MODEL or "gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=500,
        )
        return response.choices[0].message.content
    except ImportError:
        return None
    except Exception as e:
        logger.error(f"OpenAI API error: {e}")
        return None


def _call_anthropic(prompt):
    """Call Anthropic API."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=AI_API_KEY)
        response = client.messages.create(
            model=AI_MODEL or "claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
    except ImportError:
        return None
    except Exception as e:
        logger.error(f"Anthropic API error: {e}")
        return None


def call_ai(prompt):
    """
    Call the configured AI provider.
    Returns response text or None on failure.
    """
    providers = {
        "gemini": _call_gemini,
        "openai": _call_openai,
        "anthropic": _call_anthropic,
    }
    
    func = providers.get(AI_PROVIDER)
    if not func:
        return None
    
    try:
        return func(prompt)
    except Exception as e:
        logger.error(f"AI call failed: {e}")
        return None


# ============================================================
# AI REVIEW WITH CACHING (Step 26)
# ============================================================

_response_cache = {}


def _cache_key(ocr_text, candidates):
    """Generate a deterministic cache key for an OCR+candidates pair."""
    cand_str = "|".join(sorted(c.get("name", "") for c in candidates))
    raw = f"{ocr_text}||{cand_str}"
    return hashlib.md5(raw.encode()).hexdigest()


def review_medicine(ocr_text, candidates, phase10_fields, medicine_likelihood=0.9):
    """
    Main entry point for AI-assisted medicine review.
    
    Args:
        ocr_text: Original OCR text
        candidates: List of dicts with {name, score, dataset_agreement}
        phase10_fields: Dict with {strength, dosage, frequency, duration, quantity}
        medicine_likelihood: Score from Phase 9C
    
    Returns:
        Dict with AI review result including decision and confidence.
    """
    # Step 13: Non-medicine protection
    if is_non_medicine_text(ocr_text, medicine_likelihood):
        return {
            "selected_medicine": "",
            "confidence": 0.0,
            "decision": "REJECT",
            "reason": "Non-medicine text detected",
            "evidence": ocr_text,
            "medical_information_added": False,
            "source": "NON_MEDICINE_FILTER",
            "ai_called": False,
        }
    
    # Check cache (Step 26)
    key = _cache_key(ocr_text, candidates)
    if key in _response_cache:
        cached = _response_cache[key].copy()
        cached["source"] = "CACHE"
        cached["ai_called"] = False
        return cached
    
    # Check AI availability
    available, ai_status, details = check_ai_availability()
    
    if not available:
        # AI not configured — return local-only result
        result = {
            "selected_medicine": candidates[0]["name"] if candidates else "HUMAN_REVIEW_REQUIRED",
            "confidence": candidates[0]["score"] if candidates else 0.0,
            "decision": "REVIEW",
            "reason": f"AI {ai_status}: {details}. Using local result only.",
            "evidence": ocr_text,
            "medical_information_added": False,
            "source": "LOCAL_ONLY",
            "ai_called": False,
        }
        return result
    
    # Build prompt and call AI
    prompt = build_review_prompt(ocr_text, candidates, phase10_fields)
    
    try:
        response_text = call_ai(prompt)
    except Exception as e:
        logger.error(f"AI call exception: {e}")
        response_text = None
    
    if response_text is None:
        # AI call failed — fallback
        result = {
            "selected_medicine": candidates[0]["name"] if candidates else "HUMAN_REVIEW_REQUIRED",
            "confidence": candidates[0]["score"] if candidates else 0.0,
            "decision": "REVIEW",
            "reason": "AI call failed. Using local result only.",
            "evidence": ocr_text,
            "medical_information_added": False,
            "source": "AI_UNAVAILABLE",
            "ai_called": True,
        }
        return result
    
    # Parse and validate response
    result = parse_ai_response(response_text, candidates)
    result["source"] = "AI_RESPONSE"
    result["ai_called"] = True
    
    # Apply confidence policy (Step 7)
    result = apply_confidence_policy(result, candidates)
    
    # Cache the result
    _response_cache[key] = result.copy()
    
    return result


def apply_confidence_policy(ai_result, candidates):
    """
    Apply confidence threshold policy (Step 7).
    
    AI confidence alone must NEVER override strong contradictory
    local evidence.
    """
    conf = ai_result.get("confidence", 0.0)
    selected = ai_result.get("selected_medicine", "")
    
    # Find local score for the selected candidate
    local_score = 0.0
    for c in candidates:
        if c.get("name", "").lower() == selected.lower():
            local_score = c.get("score", 0.0)
            break
    
    # Policy rules
    if conf >= AI_ACCEPT_THRESHOLD and local_score >= 0.5:
        ai_result["decision"] = "ACCEPT"
        ai_result["final_status"] = "AI_VALIDATED"
    elif conf >= AI_REVIEW_THRESHOLD or local_score >= 0.7:
        ai_result["decision"] = "REVIEW" if conf < AI_ACCEPT_THRESHOLD else "ACCEPT"
        ai_result["final_status"] = "AI_REVIEW"
    else:
        ai_result["decision"] = "REVIEW"
        ai_result["final_status"] = "HUMAN_REVIEW_REQUIRED"
    
    # Safety: AI confidence alone cannot override contradictory local evidence
    if conf >= AI_ACCEPT_THRESHOLD and local_score < 0.3:
        ai_result["decision"] = "REVIEW"
        ai_result["final_status"] = "HUMAN_REVIEW_REQUIRED"
        ai_result["reason"] = (ai_result.get("reason", "") +
                                " | AI confidence high but local evidence too weak")
    
    ai_result["local_score"] = local_score
    
    return ai_result


def clear_cache():
    """Clear the response cache."""
    global _response_cache
    _response_cache = {}
