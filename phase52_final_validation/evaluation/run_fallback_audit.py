"""
Phase 52 Production Fallback Audit Script
Scans production code executable lines for hardcoded medicine fallbacks and generates phase52_fallback_audit.json
"""
import os
import re
import json

PRODUCTION_PATHS = [
    "phase45_region_first/application/pipeline.py",
    "phase45_region_first/application/app.py",
    "phase45_region_first/phase46f/retrieval/medicine_index.py",
    "phase45_region_first/phase46f/recommendation/generic_substitution_engine.py",
    "phase45_region_first/phase46f/cost/cost_optimizer.py",
    "phase45_region_first/phase46f/pharmacy/pharmacy_router.py",
    "phase50_completion/semantic/ocr_normalizer.py",
    "phase50_completion/semantic/line_reconstructor.py",
    "phase50_completion/semantic/context_reconstructor.py",
    "phase50_completion/semantic/medicine_line_detector.py",
    "phase51_recognition_optimization/semantic/medicine_line_splitter.py",
    "phase51_recognition_optimization/semantic/partial_line_handler.py",
    "phase51_recognition_optimization/retrieval/phonetic_retriever.py",
    "phase51_recognition_optimization/retrieval/candidate_scorer.py",
    "phase51_recognition_optimization/performance/ocr_router.py"
]

FORBIDDEN_TERMS = [
    "Dolo 650",
    "Neo-Mercazole",
    "Liofen",
    "Anafortan",
    "O-Tab",
    "Uriguard",
    "mock_fallback",
    "hardcoded_medicine",
    "sample_medicine"
]

def audit_fallbacks():
    audit_results = []
    total_violations = 0

    for path in PRODUCTION_PATHS:
        full_path = os.path.join("e:/Trocr", path)
        file_status = {"file": path, "status": "CLEAN", "matches": []}

        if os.path.exists(full_path):
            with open(full_path, "r", encoding="utf-8") as f:
                content = f.read()

            # Strip comments and docstrings
            clean_code = re.sub(r'""".*?"""', '', content, flags=re.DOTALL)
            clean_code = re.sub(r"'''.*?'''", '', clean_code, flags=re.DOTALL)
            lines = clean_code.splitlines()

            for line_no, line in enumerate(lines, 1):
                clean_line = line.strip()
                if clean_line.startswith("#"):
                    continue

                for term in FORBIDDEN_TERMS:
                    if term.lower() in clean_line.lower():
                        file_status["status"] = "VIOLATION_FOUND"
                        file_status["matches"].append({
                            "line_number": line_no,
                            "term": term,
                            "line_content": clean_line
                        })
                        total_violations += 1

        audit_results.append(file_status)

    report = {
        "status": "PASSED" if total_violations == 0 else "FAILED",
        "total_production_files_scanned": len(PRODUCTION_PATHS),
        "total_hardcoded_fallback_violations": total_violations,
        "policy": "ZERO hardcoded medicine fallbacks permitted in production inference paths",
        "file_audits": audit_results
    }

    out_dir = "phase52_final_validation/reports"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "phase52_fallback_audit.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[AUDIT] Fallback audit complete. Status: {report['status']} (Violations: {total_violations}) -> Saved to {out_path}")
    return report

if __name__ == "__main__":
    audit_fallbacks()
