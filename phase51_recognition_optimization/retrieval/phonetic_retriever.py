"""
Phase 51 Phonetic Retrieval Layer
Generates phonetic keys (Soundex / Phonetic N-Gram Signatures) for OCR candidate generation.
Tolerates severe handwriting corruption while ensuring phonetic similarity alone NEVER confirms a medicine candidate.
"""
import re
from typing import List, Set

def get_soundex_key(word: str) -> str:
    if not word or not isinstance(word, str):
        return "0000"
    
    clean_word = re.sub(r'[^A-Za-z]', '', word.upper())
    if not clean_word:
        return "0000"

    first_char = clean_word[0]
    mapping = {
        'B': '1', 'F': '1', 'P': '1', 'V': '1',
        'C': '2', 'G': '2', 'J': '2', 'K': '2', 'Q': '2', 'S': '2', 'X': '2', 'Z': '2',
        'D': '3', 'T': '3',
        'L': '4',
        'M': '5', 'N': '5',
        'R': '6'
    }

    code = [first_char]
    for char in clean_word[1:]:
        digit = mapping.get(char, '0')
        if digit != '0' and digit != code[-1]:
            code.append(digit)
        if len(code) == 4:
            break

    while len(code) < 4:
        code.append('0')

    return "".join(code)

class PhoneticRetriever:
    def generate_phonetic_keys(self, query_text: str) -> List[str]:
        if not query_text or not query_text.strip():
            return []

        tokens = re.findall(r'\b[A-Za-z]{3,}\b', query_text)
        # Also include full whitespace-joined word token for split OCR text (e.g., 'Neo mycin' -> 'Neomycin')
        joined_word = re.sub(r'[^A-Za-z]', '', query_text)
        if len(joined_word) >= 3 and joined_word not in tokens:
            tokens.append(joined_word)

        keys = []
        for tok in tokens:
            soundex = get_soundex_key(tok)
            if soundex != "0000":
                keys.append(soundex)

        return list(set(keys))

    def compute_phonetic_similarity(self, query_text: str, candidate_text: str) -> float:
        q_keys = self.generate_phonetic_keys(query_text)
        c_keys = self.generate_phonetic_keys(candidate_text)

        if not q_keys or not c_keys:
            return 0.0

        overlap = set(q_keys).intersection(set(c_keys))
        if overlap:
            return round(len(overlap) / float(max(len(q_keys), len(c_keys))), 4)
        return 0.0
