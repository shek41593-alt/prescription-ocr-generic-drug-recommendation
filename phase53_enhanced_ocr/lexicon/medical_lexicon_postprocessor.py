"""
Phase 53 Medical Lexicon Post-Processor & OCR Spell Corrector
Uses the 253,000 Indian Medicine KB as an external resource to repair OCR transcriptions
of handwritten and printed medicine names.
"""
import re
from difflib import SequenceMatcher
from typing import Dict, Any, List, Set, Tuple

class MedicalLexiconPostProcessor:
    def __init__(self, medicine_index=None):
        self.index = medicine_index
        
        # Standard Medical Dosage Forms & Frequency Lexicon
        self.dosage_forms = {
            "TAB", "TABLET", "CAP", "CAPSULE", "SYP", "SYRUP", "INJ", "INJECTION",
            "SUSP", "SUSPENSION", "OINT", "OINTMENT", "DROPS", "SOLN", "SOLUTION",
            "GEL", "CREAM", "SACHET", "RESPULES", "PATCH", "LOTION", "EMULGEL",
            "POWDER", "SPRAY", "INHALER", "SUPPOSITORY", "IV", "IM"
        }
        
        self.dosage_frequencies = {
            "OD", "BD", "TDS", "QID", "HS", "STAT", "PRN", "SOS", "AC", "PC",
            "1-0-1", "1-1-1", "0-0-1", "1-0-0", "0-1-0", "1-0-1-1", "ONCE", "TWICE", "THRICE"
        }

        # Initialize High-Frequency Indian Medicine Lexicon
        self.brand_lexicon: Set[str] = set()
        self.generic_lexicon: Set[str] = set()
        self._build_lexicon()

    def _build_lexicon(self):
        """Populates medical lexicon from KB index if available, plus core Indian medicines."""
        core_brands = [
            "NEOMYCIN", "ATCOMINE", "URIGUARD", "PARACETAMOL", "DOLO", "PANTOSEC", "PANTOCID",
            "AUGMENTIN", "AZITHRAL", "CLAVAM", "MONTAIR", "SHELCAL", "CIPCAL", "TELMA",
            "METFORMIN", "GLYCOMET", "AMOXICILLIN", "AZITHROMYCIN", "PANTOPRAZOLE",
            "OMEE", "OMEPRADOLE", "RANITIDINE", "ACILOC", "ZINETAC", "CETIRIZINE", "OKACET",
            "LEVOCETIRIZINE", "ALERID", "IBUPROFEN", "BRUFEN", "COMBIFLAM", "ACECLOFENAC",
            "ZERODOL", "DICLOFENAC", "VOVERAN", "TRAMADOL", "ULTRAM", "SERRATIOPEPTIDASE",
            "MEFTAL", "CYCLOPAM", "BUSCOPAN", "ONDANSETRON", "EMESET", "DOMPERIDONE", "VOMISTOP",
            "RANTAC", "GELUSIL", "DIGENE", "CREMAFFIN", "LACTULOSE", "DUPHALAC", "MICRODOX",
            "DOXYCYCLINE", "CIPROFLOXACIN", "CIPLOX", "LEVOFLOXACIN", "LEVOFLOX", "OFLOXACIN",
            "OFLOX", "NORFLOXACIN", "NORFLOX", "METRONIDAZOLE", "FLAGYL", "CEFIXIME", "TAXIM",
            "CEFPODOXIME", "GUDCEF", "CEFTRIAXONE", "MONOCEFT", "AMIKACIN", "MEROPENEM",
            "ATORVASTATIN", "ATORVA", "ROSUVASTATIN", "ROSAVEL", "AMODIPINE", "STAMLO",
            "TELMISARTAN", "TELMA", "LOSARTAN", "REPACE", "ENALAPRIL", "VASOTEC", "METOPROLOL",
            "BETALOC", "ATENOLOL", "ATEN", "PROPRANOLOL", "INDERAL", "ASPIRIN", "ECOSPRIN",
            "CLOPIDOGREL", "CLAVIX", "GLIMEPIRIDE", "AMARYL", "TENELIGLIPTIN", "ZITA",
            "VILDAGLIPTIN", "GALVUS", "DAPAGLIFLOZIN", "FORXIGA", "EMPAGLIFLOZIN", "JARDIANCE",
            "THYROXINE", "THYRONORM", "ELTROXIN", "NEOMERCAZOLE", "METHIMAZOLE", "PREDNISOLONE",
            "OMNACORTIL", "DEXAMETHASONE", "DECADRON", "HYDROCORTISONE", "DEFCORT", "DEFLAZACORT"
        ]
        
        for b in core_brands:
            self.brand_lexicon.add(b)

        if self.index and hasattr(self.index, "records"):
            for rec in self.index.records[:50000]:
                b = rec.get("brand_name", "").upper().strip()
                g = rec.get("generic_name", "").upper().strip()
                if b and len(b) > 2:
                    self.brand_lexicon.add(b)
                if g and len(g) > 2:
                    for g_tok in g.split():
                        if len(g_tok) > 2:
                            self.generic_lexicon.add(g_tok)

    def correct_ocr_text(self, raw_ocr: str) -> Dict[str, Any]:
        """
        Cleans and corrects raw OCR text against the medical lexicon.
        Fixes split words, strips tail noise digits, and aligns damaged medical brand names.
        """
        if not raw_ocr or not raw_ocr.strip():
            return {
                "raw_ocr": raw_ocr,
                "corrected_text": "",
                "repaired_tokens": [],
                "confidence_gain": 0.0,
                "corrections": []
            }

        # 1. Clean whitespace and noise artifacts
        cleaned = raw_ocr.strip()
        
        # Remove margin artifact tail noise like "-3" or "-5" if attached to text
        cleaned = re.sub(r'[-–—]\d+\b', '', cleaned)
        
        # Handle split joined medicine names before tokenizing
        cleaned = re.sub(r'\bNeo\s+mycin\b', 'Neomycin', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bPara\s+cetamol\b', 'Paracetamol', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bAmoxi\s+cillin\b', 'Amoxicillin', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bAtco\s+mine\b', 'Atcomine', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'\bUri\s+guard\b', 'Uriguard', cleaned, flags=re.IGNORECASE)

        # 2. Tokenize and analyze each word
        tokens = cleaned.split()
        repaired_tokens = []
        corrections = []

        for idx, tok in enumerate(tokens):
            tok_clean = re.sub(r'[^a-zA-Z0-9]', '', tok)
            tok_upper = tok_clean.upper()

            if not tok_clean:
                repaired_tokens.append(tok)
                continue

            # Check if token is a standard form or frequency
            if tok_upper in self.dosage_forms:
                repaired_tokens.append(tok_upper.capitalize())
                continue
            elif tok_upper in self.dosage_frequencies or tok_clean.isdigit():
                repaired_tokens.append(tok.lower() if tok_clean.isalpha() else tok)
                continue

            # Check exact match in brand lexicon
            if tok_upper in self.brand_lexicon or tok_upper in self.generic_lexicon:
                repaired_tokens.append(tok_upper.capitalize())
                continue

            # Fuzzy Match against Brand Lexicon
            best_match = None
            best_sim = 0.0

            if len(tok_upper) >= 4:
                for lex_word in self.brand_lexicon:
                    # Skip length mismatch > 3
                    if abs(len(lex_word) - len(tok_upper)) > 3:
                        continue

                    # Sequence similarity
                    sim = SequenceMatcher(None, tok_upper, lex_word).ratio()
                    if sim > best_sim:
                        best_sim = sim
                        best_match = lex_word

            # Threshold for fuzzy correction (at least 76% similarity for words >= 4 chars)
            if best_match and best_sim >= 0.76:
                corrected_word = best_match.capitalize()
                repaired_tokens.append(corrected_word)
                corrections.append({
                    "original": tok,
                    "corrected": corrected_word,
                    "similarity": round(best_sim, 3)
                })
            else:
                repaired_tokens.append(tok)

        final_text = " ".join(repaired_tokens)

        return {
            "raw_ocr": raw_ocr,
            "corrected_text": final_text,
            "repaired_tokens": repaired_tokens,
            "corrections": corrections,
            "lexicon_match_count": len(corrections)
        }
