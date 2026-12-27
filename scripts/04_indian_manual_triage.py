import os
import csv
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

BASE_DIR = r"E:\Trocr"
CLEAN_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "clean")
TRIAGE_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_manual_triage.csv")

HEADERS = [
    "filename", "document_type", "writing", "medicine", "dosage", 
    "frequency", "duration", "pii", "quality", "recommended_role"
]

class TriageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Indian Domain Manual Triage")
        self.root.geometry("1400x900")
        
        self.images = [f for f in os.listdir(CLEAN_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
        self.images.sort()
        
        self.current_idx = 0
        self.data_store = {}
        
        self.load_data()
        self.setup_ui()
        
        if self.images:
            self.load_image_data(self.current_idx)
        else:
            messagebox.showinfo("Empty Directory", "No images found in clean directory.")
            
    def load_data(self):
        if not os.path.exists(TRIAGE_CSV):
            with open(TRIAGE_CSV, "w", newline='') as f:
                writer = csv.DictWriter(f, fieldnames=HEADERS)
                writer.writeheader()
            return
            
        with open(TRIAGE_CSV, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.data_store[row["filename"]] = row
                
        # attempt to resume
        for i, img in enumerate(self.images):
            if img not in self.data_store:
                self.current_idx = i
                break

    def save_to_csv(self):
        with open(TRIAGE_CSV, "w", newline='') as f:
            writer = csv.DictWriter(f, fieldnames=HEADERS)
            writer.writeheader()
            for img in self.images:
                if img in self.data_store:
                    writer.writerow(self.data_store[img])
                
    def setup_ui(self):
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        self.img_frame = tk.Frame(self.main_frame, bg="gray")
        self.img_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(self.img_frame, bg="gray")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        self.controls_frame = tk.Frame(self.main_frame, width=400, padx=10, pady=10)
        self.controls_frame.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.lbl_progress = tk.Label(self.controls_frame, text="Progress: 0 / 0", font=("Arial", 12, "bold"))
        self.lbl_progress.pack(pady=5)
        
        self.lbl_filename = tk.Label(self.controls_frame, text="Filename: ...", font=("Arial", 10))
        self.lbl_filename.pack(pady=5)
        
        # UI vars
        self.var_doc_type = tk.StringVar(value="")
        self.var_writing = tk.StringVar(value="")
        self.var_med = tk.StringVar(value="")
        self.var_dosage = tk.StringVar(value="")
        self.var_freq = tk.StringVar(value="")
        self.var_duration = tk.StringVar(value="")
        self.var_pii = tk.StringVar(value="")
        self.var_quality = tk.StringVar(value="")
        self.var_role = tk.StringVar(value="")

        self.create_radio_group("DOCUMENT TYPE", self.var_doc_type, ["PRESCRIPTION", "CLINICAL_RECORD", "MEDICAL_NOTE", "OTHER"])
        self.create_radio_group("WRITING", self.var_writing, ["HANDWRITTEN", "PRINTED", "MIXED"])
        self.create_radio_group("MEDICINE", self.var_med, ["MEDICINE_TEXT_PRESENT", "NO_MEDICINE_TEXT", "UNCLEAR"])
        self.create_radio_group("DOSAGE", self.var_dosage, ["YES", "NO", "UNCLEAR"])
        self.create_radio_group("FREQUENCY", self.var_freq, ["YES", "NO", "UNCLEAR"])
        self.create_radio_group("DURATION", self.var_duration, ["YES", "NO", "UNCLEAR"])
        self.create_radio_group("PII", self.var_pii, ["YES", "NO", "UNCLEAR"])
        self.create_radio_group("QUALITY", self.var_quality, ["GOOD", "ACCEPTABLE", "POOR"])
        self.create_radio_group("RECOMMENDED_ROLE", self.var_role, ["TROCR_TRAINING", "TROCR_VALIDATION", "DETECTION", "END_TO_END_TEST", "REVIEW_REQUIRED", "EXCLUDE"])

        self.btn_frame = tk.Frame(self.controls_frame)
        self.btn_frame.pack(pady=20)
        
        tk.Button(self.btn_frame, text="[< Prev]", command=self.prev_img).pack(side=tk.LEFT, padx=5)
        tk.Button(self.btn_frame, text="[Save]", command=self.save_current).pack(side=tk.LEFT, padx=5)
        tk.Button(self.btn_frame, text="[Next >]", command=self.next_img).pack(side=tk.LEFT, padx=5)

    def create_radio_group(self, title, var, options):
        f = tk.LabelFrame(self.controls_frame, text=title)
        f.pack(fill=tk.X, pady=2)
        for opt in options:
            tk.Radiobutton(f, text=opt, variable=var, value=opt).pack(side=tk.LEFT, anchor=tk.W)

    def load_image_data(self, idx):
        if idx < 0 or idx >= len(self.images): return
        self.current_idx = idx
        filename = self.images[idx]
        
        # update UI
        self.lbl_progress.config(text=f"Progress: {idx+1} / {len(self.images)}")
        self.lbl_filename.config(text=f"File: {filename}")
        
        # load previously saved data if exists
        data = self.data_store.get(filename, {})
        self.var_doc_type.set(data.get("document_type", ""))
        self.var_writing.set(data.get("writing", ""))
        self.var_med.set(data.get("medicine", ""))
        self.var_dosage.set(data.get("dosage", ""))
        self.var_freq.set(data.get("frequency", ""))
        self.var_duration.set(data.get("duration", ""))
        self.var_pii.set(data.get("pii", ""))
        self.var_quality.set(data.get("quality", ""))
        self.var_role.set(data.get("recommended_role", ""))
        
        path = os.path.join(CLEAN_DIR, filename)
        img = Image.open(path)
        img.thumbnail((800, 800))
        self.tk_img = ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)
        
    def save_current(self):
        if not self.images: return
        filename = self.images[self.current_idx]
        self.data_store[filename] = {
            "filename": filename,
            "document_type": self.var_doc_type.get(),
            "writing": self.var_writing.get(),
            "medicine": self.var_med.get(),
            "dosage": self.var_dosage.get(),
            "frequency": self.var_freq.get(),
            "duration": self.var_duration.get(),
            "pii": self.var_pii.get(),
            "quality": self.var_quality.get(),
            "recommended_role": self.var_role.get()
        }
        self.save_to_csv()
        print(f"Saved {filename}")

    def next_img(self):
        self.save_current()
        if self.current_idx < len(self.images) - 1:
            self.load_image_data(self.current_idx + 1)

    def prev_img(self):
        if self.current_idx > 0:
            self.load_image_data(self.current_idx - 1)

if __name__ == "__main__":
    if not os.path.exists(CLEAN_DIR):
        print(f"Error: {CLEAN_DIR} does not exist.")
    else:
        root = tk.Tk()
        app = TriageApp(root)
        root.mainloop()
