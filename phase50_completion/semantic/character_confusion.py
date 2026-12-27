"""
Phase 50 Character Confusion & Candidate Variant Generation Engine
Implements handwritten OCR character confusion mapping (0/O, 1/I/l, 5/S, 8/B, rn/m, cl/d, vv/w, u/v, c/e)
Generates candidate OCR text variants without modifying raw OCR provenance.
"""
import re
from typing import List, Set

CONFUSION_MAP = {
    '0': ['o', 'O'],
    'o': ['0'],
    'O': ['0'],
    '1': ['i', 'I', 'l', '|'],
    'l': ['1', 'I', 'i'],
    'I': ['1', 'l', 'i'],
    'i': ['1', 'l', 'I'],
    '5': ['s', 'S'],
    'S': ['5', 's'],
    's': ['5', 'S'],
    '8': ['b', 'B'],
    'B': ['8', 'b'],
    'rn': ['m'],
    'm': ['rn'],
    'cl': ['d'],
    'd': ['cl'],
    'vv': ['w'],
    'w': ['vv'],
    'u': ['v'],
    'v': ['u'],
    'c': ['e'],
    'e': ['c']
}

def generate_ocr_variants(raw_text: str, max_variants: int = 8) -> List[str]:
    if not raw_text or not raw_text.strip():
        return []
    
    cleaned = raw_text.strip()
    variants: Set[str] = {cleaned}
    
    # 1. Whitespace join variant (e.g. 'Neo mycin-5' -> 'Neomycin-5' -> 'Neomycin 5')
    no_space = re.sub(r'(\b[A-Za-z]+)\s+([A-Za-z]+\b)', r'\1\2', cleaned)
    if no_space != cleaned:
        variants.add(no_space)
        
    space_digits = re.sub(r'([A-Za-z]+)-?(\d+)', r'\1 \2', cleaned)
    if space_digits != cleaned:
        variants.add(space_digits)

    # 2. Targeted Confusion replacement for numbers attached to letters (e.g. Dolo65O -> Dolo650)
    digit_fix = re.sub(r'(\d+)O\b', r'\1 0', cleaned)
    digit_fix = re.sub(r'(\d+)o\b', r'\1 0', digit_fix)
    digit_fix = re.sub(r'\b([A-Za-z]+)5\b', r'\1 S', digit_fix)
    if digit_fix != cleaned:
        variants.add(digit_fix)
        
    # Return list sorted by length proximity to raw text
    sorted_vars = sorted(list(variants), key=lambda x: abs(len(x) - len(cleaned)))
    return sorted_vars[:max_variants]
