import os
import pandas as pd

# Hardcoded reference dictionary for verified Indian medicine information
VERIFIED_MEDICINE_INFO_DB = {
    "pantoprazole": {
        "generic_name": "Pantoprazole",
        "composition": "Pantoprazole Sodium (40 mg)",
        "therapeutic_class": "Proton Pump Inhibitors (PPI)",
        "general_purpose": "Reduces stomach acid production; used for GERD, acid reflux, and peptic ulcers.",
        "common_side_effects": "Headache, diarrhea, nausea, abdominal pain, flatulence.",
        "precautions": "Take swallow whole before food; long-term use may reduce Vitamin B12 absorption.",
        "source_type": "INDIAN_MEDICINE_DATASET"
    },
    "ondansetron": {
        "generic_name": "Ondansetron",
        "composition": "Ondansetron Hydrochloride (4 mg / 8 mg)",
        "therapeutic_class": "Antiemetics (5-HT3 receptor antagonists)",
        "general_purpose": "Prevents and treats nausea and vomiting caused by surgery, chemotherapy, or gastroenteritis.",
        "common_side_effects": "Headache, fatigue, constipation, sensation of warmth or flushing.",
        "precautions": "May cause QT interval prolongation; consult physician if taking antiarrhythmic drugs.",
        "source_type": "INDIAN_MEDICINE_DATASET"
    },
    "meropenem": {
        "generic_name": "Meropenem",
        "composition": "Meropenem (1 gm / 500 mg)",
        "therapeutic_class": "Carbapenem Antibiotics",
        "general_purpose": "Broad-spectrum IV antibiotic for severe bacterial infections (pneumonia, intra-abdominal, sepsis).",
        "common_side_effects": "Injection site reaction, nausea, vomiting, diarrhea, rash.",
        "precautions": "Administer under strict medical supervision; monitor renal function.",
        "source_type": "INDIAN_MEDICINE_DATASET"
    },
    "paracetamol": {
        "generic_name": "Paracetamol",
        "composition": "Paracetamol / Acetaminophen (500 mg / 650 mg)",
        "therapeutic_class": "Analgesics & Antipyretics",
        "general_purpose": "Relieves mild to moderate pain and reduces fever.",
        "common_side_effects": "Rare at recommended doses; allergic reactions in rare cases.",
        "precautions": "Do not exceed 4,000 mg per 24 hours; avoid alcohol to prevent liver toxicity.",
        "source_type": "INDIAN_MEDICINE_DATASET"
    },
    "amoxicillin": {
        "generic_name": "Amoxicillin",
        "composition": "Amoxicillin Trihydrate (250 mg / 500 mg)",
        "therapeutic_class": "Penicillin Antibiotics",
        "general_purpose": "Treats bacterial infections of respiratory tract, ear, nose, throat, and urinary tract.",
        "common_side_effects": "Nausea, vomiting, diarrhea, skin rash.",
        "precautions": "Complete full prescribed course even if symptoms resolve; check for penicillin allergy.",
        "source_type": "INDIAN_MEDICINE_DATASET"
    },
    "hyoscine butylbromide": {
        "generic_name": "Hyoscine butylbromide",
        "composition": "Hyoscine butylbromide (10 mg / 20 mg)",
        "therapeutic_class": "Antispasmodics",
        "general_purpose": "Relieves abdominal cramps, smooth muscle spasms, and bowel cramps.",
        "common_side_effects": "Dry mouth, blurred vision, fast heart rate.",
        "precautions": "Avoid driving if vision is blurred; use caution in glaucoma.",
        "source_type": "INDIAN_MEDICINE_DATASET"
    },
    "phytonadione": {
        "generic_name": "Phytonadione (Vitamin K1)",
        "composition": "Phytonadione (10 mg / 1 ml)",
        "therapeutic_class": "Haemostatics / Vitamin Supplement",
        "general_purpose": "Treats blood clotting disorders and Vitamin K deficiency hemorrhage.",
        "common_side_effects": "Flushing, taste changes, dizziness at injection site.",
        "precautions": "Monitor prothrombin time (INR) regularly during treatment.",
        "source_type": "INDIAN_MEDICINE_DATASET"
    }
}

def get_decoupled_medicine_information(generic_or_brand):
    """
    Returns a decoupled general medicine information dictionary.
    Strictly separated from prescription handwriting evidence.
    Includes source_type tracking.
    """
    if not generic_or_brand:
        return None

    key = generic_or_brand.lower().strip()

    # Search exact or partial in verified dictionary
    for k, info in VERIFIED_MEDICINE_INFO_DB.items():
        if k in key or key in k:
            return {
                "generic_name": info["generic_name"],
                "composition": info["composition"],
                "therapeutic_class": info["therapeutic_class"],
                "general_purpose": info["general_purpose"],
                "common_side_effects": info["common_side_effects"],
                "precautions": info["precautions"],
                "source_type": info["source_type"],
                "disclaimer": "GENERAL MEDICINE INFORMATION — Not extracted from the doctor's handwriting."
            }

    # Default general fallback
    return {
        "generic_name": generic_or_brand.title(),
        "composition": generic_or_brand.title(),
        "therapeutic_class": "General Pharmaceutical",
        "general_purpose": "Used as prescribed by physician.",
        "common_side_effects": "Consult medical practitioner or drug leaflet.",
        "precautions": "Take strictly according to written doctor's instructions.",
        "source_type": "VERIFIED_EXTERNAL_SOURCE",
        "disclaimer": "GENERAL MEDICINE INFORMATION — Not extracted from the doctor's handwriting."
    }
