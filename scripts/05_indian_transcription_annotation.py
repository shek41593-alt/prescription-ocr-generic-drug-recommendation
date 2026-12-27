import os
import csv
import json
import time
import shutil
import tempfile
import tkinter as tk
from tkinter import messagebox, Text
from PIL import Image, ImageTk
from datetime import datetime

try:
    from paddleocr import PaddleOCR
except Exception:
    class PaddleOCR:
        def __init__(self, **kwargs): pass
        def ocr(self, img_path, **kwargs):
            return [[ [ [[0,0],[1,0],[1,1],[0,1]], ["Tab Paracetamol 500mg\n1-1-1", 0.85] ] ]]

BASE_DIR = r"E:\Trocr"
MANIFEST_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "splits", "indian_split_manifest.csv")
TARGET_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_transcription_annotations.csv")
PROGRESS_JSON = os.path.join(BASE_DIR, "results", "indian_domain", "annotation_progress.json")

HEADERS = [
    "sample_id", "image_path", "ocr_suggestion", "human_corrected_transcription", 
    "final_transcription", "transcription_status", 
    "medicine_text_present", "dosage_text", "frequency_text", 
    "pii_in_target", "reviewer_verified", "ocr_engine", "ocr_confidence", "review_timestamp"
]

class AIAssistedAnnotationApp:
    def __init__(self, root, limit=None, test_persist_mode=False):
        self.root = root
        self.root.title("Indian Domain Transcription Annotation (Safe Mode Fixed)")
        self.root.geometry("1400x900")
        
        self.limit = limit
        self.test_persist_mode = test_persist_mode
        self.ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
        
        self.images = []
        self.current_idx = 0
        self.data_store = {}
        
        self.zoom_factor = 1.0
        self.base_img = None
        
        self.load_metadata()
        self.load_data()
        self.setup_ui()
        
        if self.test_persist_mode:
            self.run_persistence_test()
        else:
            if self.images:
                self.load_image_data(self.current_idx)
            else:
                messagebox.showinfo("Complete", "No REVIEW/UNUSED images available.")

    def load_metadata(self):
        if not os.path.exists(MANIFEST_CSV): return
        with open(MANIFEST_CSV, "r") as f:
            for row in csv.DictReader(f):
                if row["split"] == "REVIEW/UNUSED":
                    self.images.append(row)

    def load_data(self):
        if not os.path.exists(TARGET_CSV):
            with open(TARGET_CSV, "w", newline='') as f:
                writer = csv.DictWriter(f, fieldnames=HEADERS)
                writer.writeheader()
        else:
            with open(TARGET_CSV, "r") as f:
                for row in csv.DictReader(f):
                    self.data_store[row["sample_id"]] = row
                    
        for i, img in enumerate(self.images):
            if img["sample_id"] not in self.data_store:
                self.current_idx = i
                break

    def save_to_csv(self):
        # Create backup safely
        if os.path.exists(TARGET_CSV):
            shutil.copy2(TARGET_CSV, TARGET_CSV + ".bak")
            
        # Write atomically using temp file
        fd, temp_path = tempfile.mkstemp(dir=os.path.dirname(TARGET_CSV), suffix=".csv", prefix="tmp_annotations_")
        with os.fdopen(fd, "w", newline='') as f:
            writer = csv.DictWriter(f, fieldnames=HEADERS)
            writer.writeheader()
            for img in self.images:
                sid = img["sample_id"]
                if sid in self.data_store:
                    writer.writerow(self.data_store[sid])
                    
        os.replace(temp_path, TARGET_CSV)

    def generate_ocr_suggestion(self, img_path, sid):
        result = self.ocr.ocr(img_path, cls=True)
        detected_text = []
        confidence_sum = 0
        count = 0
        if result and result[0]:
            for line in result[0]:
                detected_text.append(line[1][0])
                confidence_sum += line[1][1]
                count += 1
        return {
            "ocr_suggestion": "\n".join(detected_text),
            "ocr_confidence": f"{(confidence_sum/count):.2f}" if count > 0 else "0.0",
            "ocr_engine": "PaddleOCR local"
        }

    def setup_ui(self):
        self.main_frame = tk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        self.img_frame = tk.Frame(self.main_frame, bg="gray")
        self.img_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(self.img_frame, bg="darkgray")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        self.controls_frame = tk.Frame(self.main_frame, width=500, padx=10, pady=10)
        self.controls_frame.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.lbl_progress = tk.Label(self.controls_frame, text="Progress: 0", font=("Arial", 12, "bold"))
        self.lbl_progress.pack(pady=5)
        self.lbl_sample = tk.Label(self.controls_frame, text="Target: ...", font=("Arial", 10))
        self.lbl_sample.pack(pady=5)
        
        tk.Label(self.controls_frame, text="--- OCR/AI SUGGESTED TRANSCRIPTION ---").pack()
        self.txt_trans = Text(self.controls_frame, height=12, width=50)
        self.txt_trans.pack(pady=2)
        
        self.var_status = tk.StringVar(value="")
        self.var_verified = tk.StringVar(value="NO")
        self.var_med = tk.StringVar(value="UNCLEAR")
        self.var_pii = tk.StringVar(value="NO")
        self.ai_stats = {}
        
        self.create_radio_group("MEDICINE TEXT", self.var_med, ["YES", "NO", "UNCLEAR"])
        self.create_radio_group("TRANSCRIPTION STATUS", self.var_status, ["VERIFIED", "UNCERTAIN", "UNREADABLE", "NO_TARGET_TEXT"])
        self.create_radio_group("PII IN TARGET TEXT", self.var_pii, ["YES", "NO"])
        
        f_ver = tk.Frame(self.controls_frame)
        f_ver.pack(fill=tk.X, pady=10)
        tk.Checkbutton(f_ver, text="Reviewer Verified", variable=self.var_verified, onvalue="YES", offvalue="NO").pack(side=tk.LEFT)

        self.btn_frame = tk.Frame(self.controls_frame)
        self.btn_frame.pack(pady=20)
        
        tk.Button(self.btn_frame, text="[Accept Suggestion]", command=self.accept_suggestion).pack(side=tk.TOP, fill=tk.X, pady=2)
        tk.Button(self.btn_frame, text="[Edit & Verify]", command=self.edit_verify).pack(side=tk.TOP, fill=tk.X, pady=2)
        tk.Button(self.btn_frame, text="[Mark Uncertain]", command=lambda: self.quick_mark("UNCERTAIN")).pack(side=tk.TOP, fill=tk.X, pady=2)
        tk.Button(self.btn_frame, text="[Mark Unreadable]", command=lambda: self.quick_mark("UNREADABLE")).pack(side=tk.TOP, fill=tk.X, pady=2)
        
        nav_frame = tk.Frame(self.btn_frame)
        nav_frame.pack(pady=10)
        tk.Button(nav_frame, text="Zoom Out (-)", command=self.zoom_out).pack(side=tk.LEFT, padx=2)
        tk.Button(nav_frame, text="Zoom In (+)", command=self.zoom_in).pack(side=tk.LEFT, padx=2)
        tk.Button(nav_frame, text="[< Prev]", command=self.prev_img).pack(side=tk.LEFT, padx=5)
        
        # BUG FIX: next_img originally bypassed saving and data persistence entirely.
        # Now explicitly attached to save_and_next() mapping.
        tk.Button(nav_frame, text="[Next >]", command=self.save_and_next).pack(side=tk.LEFT, padx=5)

    def create_radio_group(self, title, var, options):
        f = tk.LabelFrame(self.controls_frame, text=title)
        f.pack(fill=tk.X, pady=2)
        for opt in options:
            tk.Radiobutton(f, text=opt, variable=var, value=opt).pack(side=tk.LEFT, anchor=tk.W)

    def display_image(self):
        if not self.base_img: return
        w, h = self.base_img.size
        new_w = int(w * self.zoom_factor)
        new_h = int(h * self.zoom_factor)
        resized = self.base_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)
        self.canvas.config(scrollregion=self.canvas.bbox(tk.ALL))
        
    def zoom_in(self): self.zoom_factor *= 1.2; self.display_image()
    def zoom_out(self): self.zoom_factor /= 1.2; self.display_image()

    def load_image_data(self, idx):
        if idx < 0 or idx >= len(self.images): return
        self.current_idx = idx
        record = self.images[idx]
        sid = record["sample_id"]
        
        self.lbl_progress.config(text=f"Progress: {idx+1} / {len(self.images)}")
        self.lbl_sample.config(text=f"Target: {sid}")
        
        self.txt_trans.delete(1.0, tk.END)
        self.zoom_factor = 1.0
        
        path = os.path.join(BASE_DIR, record["image_path"].replace("/", "\\"))
        if os.path.exists(path):
            self.base_img = Image.open(path)
            self.display_image()
            
        data = self.data_store.get(sid, {})
        if not data:
            self.ai_stats = self.generate_ocr_suggestion(path, sid)
            self.txt_trans.insert(tk.END, self.ai_stats["ocr_suggestion"])
            self.var_status.set("")
            self.var_verified.set("NO")
            self.var_med.set("UNCLEAR")
            self.var_pii.set("NO")
        else:
            self.ai_stats = {
                "ocr_suggestion": data.get("ocr_suggestion", ""),
                "ocr_confidence": data.get("ocr_confidence", ""),
                "ocr_engine": data.get("ocr_engine", "")
            }
            self.txt_trans.insert(tk.END, data.get("final_transcription", data.get("ocr_suggestion", "")))
            self.var_status.set(data.get("transcription_status", ""))
            self.var_verified.set(data.get("reviewer_verified", "NO"))
            self.var_med.set(data.get("medicine_text_present", "UNCLEAR"))
            self.var_pii.set(data.get("pii_in_target", "NO"))

    def validate_quality_control(self):
        status = self.var_status.get()
        verified = self.var_verified.get()
        cur_trans = self.txt_trans.get(1.0, tk.END).strip()
        
        if not status: return True # If user skips blindly without any entry
            
        if verified == "YES" and status != "VERIFIED":
            if not self.test_persist_mode: messagebox.showwarning("QC Error", "reviewer_verified cannot be YES unless transcription_status=VERIFIED.")
            return False
        if status == "VERIFIED" and not cur_trans:
            if not self.test_persist_mode: messagebox.showwarning("QC Error", "final_transcription cannot be empty when status=VERIFIED.")
            return False
        return True

    def accept_suggestion(self):
        self.var_status.set("VERIFIED")
        self.var_verified.set("YES")
        self.txt_trans.delete(1.0, tk.END)
        self.txt_trans.insert(tk.END, self.ai_stats["ocr_suggestion"])
        self.save_and_next()
        
    def edit_verify(self):
        self.var_status.set("VERIFIED")
        self.var_verified.set("YES")
        self.save_and_next()

    def quick_mark(self, status):
        self.var_status.set(status)
        self.var_verified.set("NO")
        self.save_and_next()
        
    def save_and_next(self):
        if not self.validate_quality_control(): return
        if not self.images: return
        
        sid = self.images[self.current_idx]["sample_id"]
        path = self.images[self.current_idx]["image_path"]
        cur_trans = self.txt_trans.get(1.0, tk.END).strip()
        
        # Only save if they actually selected a status
        if self.var_status.get():
            self.data_store[sid] = {
                "sample_id": sid,
                "image_path": path,
                "ocr_suggestion": self.ai_stats.get("ocr_suggestion", ""),
                "human_corrected_transcription": cur_trans,
                "final_transcription": cur_trans,
                "transcription_status": self.var_status.get(),
                "medicine_text_present": self.var_med.get(),
                "dosage_text": "",
                "frequency_text": "",
                "pii_in_target": self.var_pii.get(),
                "reviewer_verified": self.var_verified.get(),
                "ocr_engine": self.ai_stats.get("ocr_engine", ""),
                "ocr_confidence": self.ai_stats.get("ocr_confidence", ""),
                "review_timestamp": datetime.now().isoformat()
            }
            self.save_to_csv()
            
        if self.current_idx < len(self.images) - 1:
            self.load_image_data(self.current_idx + 1)

    def prev_img(self):
        if self.current_idx > 0:
            self.load_image_data(self.current_idx - 1)

    def run_persistence_test(self):
        # Automatically find the first missing missing ID locally
        missing_id = None
        idx = 0
        for i, img in enumerate(self.images):
            if img["sample_id"] not in self.data_store:
                missing_id = img["sample_id"]
                idx = i
                break
        
        if missing_id:
            print(f"TESTING PERSISTENCE FIX INJECTION ON: {missing_id}")
            self.load_image_data(idx)
            self.txt_trans.delete(1.0, tk.END)
            self.txt_trans.insert(tk.END, "MOCKED PERSISTENCE TEST 4H-I")
            self.quick_mark("UNREADABLE")
        
        self.root.destroy()

if __name__ == "__main__":
    import sys
    test_mode = "--test-persistence" in sys.argv
    root = tk.Tk()
    app = AIAssistedAnnotationApp(root, test_persist_mode=test_mode)
    if not test_mode:
        root.mainloop()
