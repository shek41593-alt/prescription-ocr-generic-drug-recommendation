"""
Phase 61B Context-Aware Abbreviation Resolver
Detects prescription abbreviations, retrieves expansions from local medical knowledge base,
evaluates context, and provides suggested expansions without overwriting raw OCR text.
Refuses automatic resolution when abbreviations remain ambiguous.
"""
import re
from typing import Dict, Any, List
from backend.app.db.sqlite_db import db


class AbbreviationResolver:
    """Context-aware prescription abbreviation detection & resolution service."""

    def resolve_line_abbreviations(self, raw_line_text: str) -> Dict[str, Any]:
        if not raw_line_text or not raw_line_text.strip():
            return {
                "raw_text": raw_line_text,
                "detected_abbreviations": [],
                "suggested_expansion": None,
                "has_ambiguity": False,
                "status": "NO_ABBREVIATIONS_FOUND"
            }

        # Query all abbreviations from database
        all_abbrs = db.search_abbreviations()
        abbr_map = {a["abbreviation"].upper(): a for a in all_abbrs}

        # Tokenize line while keeping word boundaries
        words = re.findall(r'\b[A-Za-z]+\b', raw_line_text)
        detected = []
        has_ambiguity = False
        expansions_list = []

        for w in words:
            w_upper = w.upper()
            if w_upper in abbr_map:
                record = abbr_map[w_upper]
                expansions = record.get("possible_expansions", [])
                is_ambig = record.get("is_ambiguous", False) or len(expansions) > 1

                item = {
                    "token": w,
                    "abbreviation": record["abbreviation"],
                    "possible_expansions": expansions,
                    "domain_context": record.get("domain_context", "GENERAL"),
                    "source": record.get("source", "Pharmacopeia"),
                    "is_ambiguous": is_ambig,
                    "review_status": record.get("review_status", "VERIFIED")
                }

                if is_ambig:
                    has_ambiguity = True

                detected.append(item)
                # Formulate suggestion string
                if len(expansions) == 1:
                    expansions_list.append(f"{w} -> {expansions[0]}")
                elif len(expansions) > 1:
                    expansions_list.append(f"{w} -> [AMBIGUOUS: {' / '.join(expansions)}]")

        # Determine overall status
        if not detected:
            status = "NO_ABBREVIATIONS_FOUND"
            suggested_summary = None
        elif has_ambiguity:
            status = "AMBIGUOUS_EXPANSION_SUGGESTION"
            suggested_summary = "; ".join(expansions_list)
        else:
            status = "UNAMBIGUOUS_EXPANSION_SUGGESTION"
            suggested_summary = "; ".join(expansions_list)

        return {
            "raw_text": raw_line_text,
            "detected_abbreviations": detected,
            "suggested_expansion": suggested_summary,
            "has_ambiguity": has_ambiguity,
            "status": status,
            "disclaimer": "Abbreviation expansions are provided for pharmacist reference only and do not modify raw OCR evidence."
        }


abbreviation_resolver = AbbreviationResolver()
