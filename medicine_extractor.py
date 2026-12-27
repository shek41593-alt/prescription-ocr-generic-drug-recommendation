import re

def extract_medicine_candidate(raw_ocr):
    if not raw_ocr:
        return ""
    
    candidate = raw_ocr
    
    # regex for prefix like Tab, Tab., T., Capsule, Cap, etc.
    prefix_pattern = r'^(?:tabs?|t\.|tab\.|tablet|caps?|capsule|c\.|cap\.|syp\.|syr\.|syp|syr|inj\.|inj|cream|oint\.|ointment|drops?|\bdr\.)(?:\s+|-|:)+(\S.*)$'
    
    match = re.match(prefix_pattern, candidate, flags=re.IGNORECASE)
    if match:
        candidate = match.group(1)
        
    # Attempt to split off trailing dosage like "1-0-1", "x 2d", "200mg" vaguely.
    dosage_pattern = r'\s+(?:\d+-\d+-\d+|\d+mg|\d+\.\d+mg|x\s*\d+d|\d+\s*ml|\d+rpm)'
    match_dosage = re.search(dosage_pattern, candidate, flags=re.IGNORECASE)
    if match_dosage:
        candidate = candidate[:match_dosage.start()]
    
    candidate = candidate.strip()
    return candidate
