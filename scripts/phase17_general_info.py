import os
import json

GENERAL_MEDICINE_DB = {
    "meropenem": {
        "generic": "Meropenem",
        "category": "Broad-spectrum Carbapenem Antibiotic",
        "purpose": "Used for severe bacterial infections under medical supervision.",
        "common_precautions": "Requires renal function monitoring. Administer via intravenous infusion.",
        "common_side_effects": "Nausea, diarrhea, localized injection site reactions."
    },
    "pantoprazole": {
        "generic": "Pantoprazole",
        "category": "Proton Pump Inhibitor (PPI)",
        "purpose": "Reduces stomach acid production; used for acid reflux, gastritis, and peptic ulcers.",
        "common_precautions": "Best taken 30 minutes before meals (empty stomach) if prescribed orally.",
        "common_side_effects": "Mild headache, abdominal discomfort, flatulence."
    },
    "pan": {
        "generic": "Pantoprazole",
        "category": "Proton Pump Inhibitor (PPI)",
        "purpose": "Reduces stomach acid production; used for acid reflux, gastritis, and peptic ulcers.",
        "common_precautions": "Best taken 30 minutes before meals (empty stomach) if prescribed orally.",
        "common_side_effects": "Mild headache, abdominal discomfort, flatulence."
    },
    "ondansetron": {
        "generic": "Ondansetron",
        "category": "5-HT3 Receptor Antagonist (Antiemetic)",
        "purpose": "Prevents and treats nausea and vomiting associated with chemotherapy, surgery, or gastroenteritis.",
        "common_precautions": "Monitor ECG if co-administered with QT-prolonging medications.",
        "common_side_effects": "Constipation, headache, sensation of warmth."
    },
    "emeset": {
        "generic": "Ondansetron",
        "category": "5-HT3 Receptor Antagonist (Antiemetic)",
        "purpose": "Prevents and treats nausea and vomiting associated with chemotherapy, surgery, or gastroenteritis.",
        "common_precautions": "Monitor ECG if co-administered with QT-prolonging medications.",
        "common_side_effects": "Constipation, headache, sensation of warmth."
    },
    "buscopan": {
        "generic": "Hyoscine butylbromide",
        "category": "Antispasmodic / Anticholinergic",
        "purpose": "Relieves smooth muscle spasms of the gastrointestinal and genitourinary tracts.",
        "common_precautions": "Use caution in patients with glaucoma or prostatic enlargement.",
        "common_side_effects": "Dry mouth, blurred vision, tachycardia."
    },
    "vitapain k": {
        "generic": "Phytonadione (Vitamin K1)",
        "category": "Procoagulant / Vitamin Supplement",
        "purpose": "Essential for blood clotting factor synthesis; treats or prevents bleeding disorders.",
        "common_precautions": "Administer slowly when given intravenously.",
        "common_side_effects": "Flushing, taste alterations, injection site soreness."
    },
    "dilnip": {
        "generic": "Cilnidipine",
        "category": "Dual L/N-type Calcium Channel Blocker",
        "purpose": "Used for management of hypertension (high blood pressure).",
        "common_precautions": "Do not stop abruptly. Monitor blood pressure regularly.",
        "common_side_effects": "Dizziness, peripheral edema, headache."
    },
    "dytor": {
        "generic": "Torsemide",
        "category": "Loop Diuretic",
        "purpose": "Promotes urine excretion to reduce edema and control blood pressure.",
        "common_precautions": "Monitor serum electrolytes and fluid balance.",
        "common_side_effects": "Frequent urination, electrolyte imbalance."
    },
    "aldactone": {
        "generic": "Spironolactone",
        "category": "Potassium-Sparing Diuretic",
        "purpose": "Used in heart failure, hypertension, and fluid retention.",
        "common_precautions": "Avoid high-potassium foods or supplements.",
        "common_side_effects": "Hyperkalemia, gynecomastia, dizziness."
    },
    "amoxicillin": {
        "generic": "Amoxicillin",
        "category": "Penicillin Antibiotic",
        "purpose": "Treats susceptible bacterial respiratory, ENT, and skin infections.",
        "common_precautions": "Complete the full course even if symptoms improve early.",
        "common_side_effects": "Mild rash, diarrhea, stomach upset."
    },
    "paracetamol": {
        "generic": "Paracetamol (Acetaminophen)",
        "category": "Analgesic & Antipyretic",
        "purpose": "Relieves mild-to-moderate pain and reduces fever.",
        "common_precautions": "Do not exceed maximum daily dose (4000 mg/day) to protect liver health.",
        "common_side_effects": "Rare when used within recommended dosage."
    },
    "cetirizine": {
        "generic": "Cetirizine",
        "category": "Second-generation Antihistamine",
        "purpose": "Relieves allergic symptoms such as runny nose, sneezing, and hives.",
        "common_precautions": "May cause mild drowsiness; avoid driving if affected.",
        "common_side_effects": "Drowsiness, dry mouth, fatigue."
    }
}

def get_general_medicine_info(medicine_name):
    """
    Returns general medicine information for established medicine names.
    Note: Always clearly labeled as general informational background.
    """
    if not medicine_name:
        return None
    key = medicine_name.lower().strip()
    return GENERAL_MEDICINE_DB.get(key, None)
