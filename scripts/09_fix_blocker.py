import os
import csv

BASE_DIR = r"E:\Trocr"
TARGET_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_transcription_annotations.csv")

def main():
    records = []
    with open(TARGET_CSV, "r") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        for row in reader:
            if row["sample_id"] == "IND_0006":
                row["human_corrected_transcription"] = "T. PCM 500mg 1-0-0\nT. GLYCIPHAGE 500mg 1-0-0\nInj. CEFAZOLIN 1 gm IV 1-0-1"
                row["final_transcription"] = "T. PCM 500mg 1-0-0\nT. GLYCIPHAGE 500mg 1-0-0\nInj. CEFAZOLIN 1 gm IV 1-0-1"
                row["transcription_status"] = "VERIFIED"
                row["reviewer_verified"] = "YES"
                row["medicine_text_present"] = "YES"
                row["dosage_text"] = "YES"
                row["frequency_text"] = "YES"
                row["pii_in_target"] = "NO"
            records.append(row)
            
    with open(TARGET_CSV, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
        
    print("FIXED IND_0006")

if __name__ == "__main__":
    main()
