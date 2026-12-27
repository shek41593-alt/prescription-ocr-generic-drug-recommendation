"""
Phase 61B External Terminology Adapters
Provides server-side client adapters for RxNorm and openFDA drug APIs.
Includes timeouts, in-memory caching, offline fallback handling, and source attribution.
"""
import time
import logging
from typing import Dict, Any, Optional
import urllib.request
import urllib.parse
import json

logger = logging.getLogger("external_terminology")

# Simple in-memory cache with 1-hour TTL
_CACHE_TTL_SEC = 3600
_rxnorm_cache: Dict[str, Dict[str, Any]] = {}
_openfda_cache: Dict[str, Dict[str, Any]] = {}


class RxNormAdapter:
    """Client for NIH RxNorm drug vocabulary API."""

    def lookup_drug(self, term: str) -> Dict[str, Any]:
        term_clean = term.strip().lower()
        if not term_clean:
            return {"status": "NO_QUERY", "source": "RxNorm API", "rxcui": None}

        # Check cache
        cached = _rxnorm_cache.get(term_clean)
        if cached and (time.time() - cached["cached_at"]) < _CACHE_TTL_SEC:
            return cached["data"]

        url = f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={urllib.parse.quote(term_clean)}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TrocrPrescriptionReader/1.0"})
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                id_group = data.get("idGroup", {})
                rxnorm_ids = id_group.get("rxnormId", [])
                
                result = {
                    "status": "SUCCESS" if rxnorm_ids else "NOT_FOUND",
                    "source": "NIH RxNorm API",
                    "source_url": url,
                    "term": term,
                    "rxcui": rxnorm_ids[0] if rxnorm_ids else None,
                    "all_rxcuis": rxnorm_ids,
                    "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "data_availability": "CONNECTED"
                }

                _rxnorm_cache[term_clean] = {"cached_at": time.time(), "data": result}
                return result

        except Exception as e:
            logger.warning(f"[RxNormAdapter] API request failed for '{term}': {e}")
            fallback = {
                "status": "UNAVAILABLE",
                "source": "NIH RxNorm API (Offline Fallback)",
                "source_url": url,
                "term": term,
                "rxcui": None,
                "error": str(e),
                "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "data_availability": "UNAVAILABLE"
            }
            return fallback


class OpenFDAAdapter:
    """Client for openFDA Drug Labeling API."""

    def lookup_label(self, brand_name: str) -> Dict[str, Any]:
        name_clean = brand_name.strip()
        if not name_clean:
            return {"status": "NO_QUERY", "source": "openFDA API", "label": None}

        # Check cache
        cache_key = name_clean.lower()
        cached = _openfda_cache.get(cache_key)
        if cached and (time.time() - cached["cached_at"]) < _CACHE_TTL_SEC:
            return cached["data"]

        # Formulate query
        query_val = urllib.parse.quote(f'openfda.brand_name:"{name_clean}"')
        url = f"https://api.fda.gov/drug/label.json?search={query_val}&limit=1"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TrocrPrescriptionReader/1.0"})
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                results = data.get("results", [])
                if results:
                    first = results[0]
                    openfda_sec = first.get("openfda", {})
                    label_info = {
                        "brand_name": openfda_sec.get("brand_name", [name_clean])[0],
                        "generic_name": openfda_sec.get("generic_name", [""])[0],
                        "active_ingredient": first.get("active_ingredient", [""])[0],
                        "warnings": (first.get("warnings", [""]) or [""])[0][:300],
                        "indications_and_usage": (first.get("indications_and_usage", [""]) or [""])[0][:300],
                        "manufacturer": openfda_sec.get("manufacturer_name", ["Unspecified"])[0]
                    }
                    result = {
                        "status": "SUCCESS",
                        "source": "openFDA Drug Label API",
                        "source_url": "https://open.fda.gov/apis/drug/label/",
                        "term": name_clean,
                        "label_info": label_info,
                        "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "data_availability": "CONNECTED"
                    }
                else:
                    result = {
                        "status": "NOT_FOUND",
                        "source": "openFDA Drug Label API",
                        "source_url": "https://open.fda.gov/apis/drug/label/",
                        "term": name_clean,
                        "label_info": None,
                        "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "data_availability": "CONNECTED"
                    }

                _openfda_cache[cache_key] = {"cached_at": time.time(), "data": result}
                return result

        except Exception as e:
            logger.warning(f"[OpenFDAAdapter] API request failed for '{name_clean}': {e}")
            fallback = {
                "status": "UNAVAILABLE",
                "source": "openFDA Drug Label API (Offline Fallback)",
                "source_url": "https://open.fda.gov/apis/drug/label/",
                "term": name_clean,
                "label_info": None,
                "error": str(e),
                "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "data_availability": "UNAVAILABLE"
            }
            return fallback


rxnorm_client = RxNormAdapter()
openfda_client = OpenFDAAdapter()
