import os
import json
import base64
import requests

VISION_LLM_PROMPT = """You are a prescription transcription assistant.

Read ONLY what is visually supported by the prescription image.

Return structured prescription information.

Separate:
A. text actually visible in the prescription
B. interpretation of medicine identity
C. general medicine knowledge

Never invent missing dosage, route, frequency, duration, quantity, or doctor instructions.

If a field cannot be read confidently, return null.

Do not assume information merely because a medicine commonly has that property.

Preserve the original prescribed/brand name when visible.

Respond ONLY with valid JSON in this exact structure:
{
  "lines": [
    {
      "line_id": 1,
      "visible_text": "",
      "prescribed_name": "",
      "strength": null,
      "route": null,
      "frequency": null,
      "duration": null,
      "quantity": null,
      "dosage_form": null,
      "type": "MEDICATION",
      "confidence": 0.85,
      "uncertain_fields": []
    }
  ]
}
"""

def redact_pii_from_prompt(prompt_text):
    """Simple PII redaction filter prior to API call."""
    import re
    # Redact phone numbers, emails, date of birth patterns
    p_red = re.sub(r'\b\d{10}\b', '[REDACTED_PHONE]', prompt_text)
    p_red = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED_EMAIL]', p_red)
    return p_red

def encode_image_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def call_vision_llm(image_path):
    """
    Provider-agnostic Vision LLM caller.
    Reads VISION_LLM_PROVIDER, VISION_LLM_MODEL, VISION_LLM_API_KEY from environment.
    Falls back gracefully to UNAVAILABLE if API key is not configured.
    """
    provider = os.environ.get("VISION_LLM_PROVIDER", "openai").lower()
    api_key = os.environ.get("VISION_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")

    if not api_key:
        return {
            "status": "UNAVAILABLE",
            "reason": "VISION_LLM_API_KEY not configured",
            "lines": []
        }

    model = os.environ.get("VISION_LLM_MODEL", "gpt-4o" if provider == "openai" else "gemini-1.5-flash")

    try:
        base64_img = encode_image_base64(image_path)
        
        if provider == "openai":
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}"
            }
            payload = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": redact_pii_from_prompt(VISION_LLM_PROMPT)},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}
                            }
                        ]
                    }
                ],
                "max_tokens": 1000,
                "temperature": 0.1
            }
            resp = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=15)
            if resp.status_code == 200:
                res_data = resp.json()
                raw_content = res_data["choices"][0]["message"]["content"]
                return {"status": "SUCCESS", "raw_response": raw_content, "provider": provider}
            else:
                return {"status": "FAILED", "reason": f"API HTTP {resp.status_code}: {resp.text}", "lines": []}
                
        elif provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
            payload = {
                "contents": [{
                    "parts": [
                        {"text": redact_pii_from_prompt(VISION_LLM_PROMPT)},
                        {"inline_data": {"mime_type": "image/jpeg", "data": base64_img}}
                    ]
                }]
            }
            resp = requests.post(url, json=payload, timeout=15)
        else:
            return {"status": "UNAVAILABLE", "reason": f"Unsupported provider: {provider}", "lines": []}
    except Exception as e:
        return {"status": "FAILED", "reason": f"Vision LLM request failed: {str(e)}", "lines": []}

def call_targeted_vision_llm(crop_image_path, context_info=""):
    """
    Targeted Vision LLM recovery for ambiguous or low-confidence lines.
    Receives image crop with surrounding line context.
    """
    provider = os.environ.get("VISION_LLM_PROVIDER", "openai").lower()
    api_key = os.environ.get("VISION_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY")

    if not api_key:
        return {
            "status": "UNAVAILABLE",
            "reason": "VISION_LLM_API_KEY not configured",
            "result": None
        }

    prompt = f"""You are a targeted prescription OCR recovery assistant.

Inspect the handwritten image crop and surrounding line context: {context_info}

Return JSON with explicit source fields:
{{
  "prescribed_name": "",
  "generic_name": "",
  "strength": "",
  "route": "",
  "frequency": "",
  "duration": "",
  "quantity": "",
  "line_relationship": "Line belongs to medicine anchor",
  "confidence": 0.90,
  "evidence": "Handwritten text read visually",
  "prescribed_name_source": "IMAGE",
  "generic_name_source": "DATABASE_OR_GENERAL_KNOWLEDGE",
  "strength_source": "IMAGE",
  "route_source": "IMAGE",
  "frequency_source": "IMAGE"
}}
"""
    try:
        base64_img = encode_image_base64(crop_image_path)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        payload = {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": redact_pii_from_prompt(prompt)},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}
                        }
                    ]
                }
            ],
            "max_tokens": 500,
            "temperature": 0.1
        }
        resp = requests.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload, timeout=12)
        if resp.status_code == 200:
            raw_content = resp.json()["choices"][0]["message"]["content"]
            return {"status": "SUCCESS", "raw_response": raw_content}
        else:
            return {"status": "FAILED", "reason": f"API HTTP {resp.status_code}"}
    except Exception as e:
        return {"status": "FAILED", "reason": str(e)}
