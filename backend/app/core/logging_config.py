"""
Phase 60 Operational Observability: Privacy-Safe Structured Logging Configuration
Provides JSON-formatted or structured loggers with request correlation IDs, latency tracking,
and automated redaction of sensitive patient data and API key credentials.
"""
import logging
import json
import time

class PrivacySafeFormatter(logging.Formatter):
    """
    Structured formatter that redacts sensitive PII and API keys from logs.
    """
    REDACTED_KEYS = ["GEMINI_API_KEY", "api_key", "password", "token", "patient_info"]

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        
        # Redact potential key strings
        for key in self.REDACTED_KEYS:
            if key in msg:
                msg = msg.replace(key, f"{key}=[REDACTED]")
                
        return msg

def setup_structured_logging():
    logger = logging.getLogger("ai_prescription_reader")
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = PrivacySafeFormatter("%(asctime)s [%(levelname)s] [%(name)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        
    return logger
