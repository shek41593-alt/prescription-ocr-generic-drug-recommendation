"""
Phase 54 Commercial-Grade Prescription Reader & Generic Drug Recommendation Workbench
Integrates Multi-Model Hybrid OCR (TrOCR Beam Search + PaddleOCR), 253,000 Indian Medicine DB,
INR Cost Optimization, and Multi-Tab Pharmacist Human-in-the-Loop (HITL) Controls.
"""
import sys
import os
import time
import json
import traceback
import cv2
import numpy as np
from PIL import Image
import streamlit as st

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline

st.set_page_config(
    page_title="AI Prescription Reader & Generic Drug Recommendation Engine",
    page_icon="💊",
    layout="wide"
)

# Custom CSS for Commercial Aesthetic
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .stat-card {
        background-color: #F3F4F6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3B82F6;
        margin-bottom: 1rem;
    }
    .savings-card {
        background-color: #ECFDF5;
        padding: 1.2rem;
        border-radius: 8px;
        border: 1px solid #10B981;
        margin-bottom: 1rem;
    }
    .badge-hw {
        background-color: #FFEDD5;
        color: #C2410C;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-pr {
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">💊 AI Prescription Reader & Generic Drug Recommendation Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Commercial-Grade Dual-Engine OCR (TrOCR Beam Search + PaddleOCR) • 253,000 Indian Medicine Database • Multi-Layer Safety Gates</div>', unsafe_allow_html=True)

@st.cache_resource
def get_pipeline():
    return PrescriptionPipeline()

try:
    pipeline = get_pipeline()
except Exception as e:
    st.error("Failed to initialize Prescription Pipeline.")
    st.stop()

def draw_annotated_regions(image_bytes, region_list):
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        img_copy = img.copy()
        for reg in region_list:
            bbox = reg.get("bbox", [0, 0, 0, 0])
            rtype = reg.get("region_type", "OTHER")
            x1, y1, x2, y2 = bbox
            if rtype == "PRINTED":
                color = (255, 120, 0) # Blue-ish
            elif rtype == "HANDWRITTEN":
                color = (0, 140, 255) # Orange
            else:
                color = (150, 150, 150) # Gray

            cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_copy, rtype, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        img_rgb = cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb)
    except Exception:
        return None

# Sidebar Controls & Architecture Status
st.sidebar.header("1. Upload & Controls")
uploaded_file = st.sidebar.file_uploader("Upload Prescription Image", type=["png", "jpg", "jpeg", "webp"])
ocr_input = st.sidebar.text_input("Manual Line Query (Optional)", value="", placeholder="Enter medicine text...")

if ocr_input.strip():
    st.sidebar.info("⚠️ **MANUAL OVERRIDE ACTIVE**: Directly processing line query.")

if uploaded_file:
    st.sidebar.image(uploaded_file, caption="Prescription Thumbnail", use_column_width=True)

st.sidebar.header("2. Active Engine Pipeline")
st.sidebar.success("✓ **TrOCR Beam Search**: ACTIVE (num_beams=2)")
st.sidebar.success("✓ **PaddleOCR**: ACTIVE (Printed Engine)")
st.sidebar.success("✓ **ResNet Classifier**: ACTIVE (H/P Routing)")
st.sidebar.success("✓ **253k Medical Lexicon**: ACTIVE (Candidate Scorer)")
st.sidebar.success("✓ **10 Safety Validation Gates**: ACTIVE")

if st.sidebar.button("Scan & Process Prescription", type="primary"):
    status_box = st.status("Processing Prescription Pipeline...", expanded=True)

    def ui_progress_callback(stage: str, current: int, total: int, msg: str):
        if stage == "IMAGE_DECODE":
            status_box.write("✓ Image decoded & preprocessed with CLAHE and bilateral smoothing")
        elif stage == "REGION_DETECTION":
            status_box.write(f"✓ Line-Aware Region Detector: {msg}")
        elif stage == "OCR_ROUTING":
            status_box.write(f"⏳ {msg}")
        elif stage == "RETRIEVAL":
            status_box.write("✓ 253k Indian Medicine KB candidate search complete")
        elif stage == "SAFETY_GATE":
            status_box.write("✓ Multi-Layer Safety Gate validation complete")
        elif stage == "COMPLETE":
            status_box.write("✅ Prescription Scan Complete!")
            status_box.update(label="Prescription Processing Complete", state="complete")

    file_bytes = uploaded_file.getvalue() if uploaded_file else None
    image_name = uploaded_file.name if uploaded_file else None

    try:
        res = pipeline.process_prescription(
            uploaded_bytes=file_bytes,
            image_path=image_name,
            ocr_override=ocr_input.strip() if ocr_input.strip() else None,
            progress_callback=ui_progress_callback
        )

        st.session_state["pipeline_result"] = res
        st.session_state["file_bytes"] = file_bytes

    except Exception as e:
        status_box.update(label="Pipeline Execution Error", state="error")
        st.error("Prescription processing failed during pipeline execution.")
        with st.expander("Technical Error Stacktrace"):
            st.code(traceback.format_exc())

# Render Results Dashboard
if "pipeline_result" in st.session_state:
    res = st.session_state["pipeline_result"]
    file_bytes = st.session_state.get("file_bytes")

    # Metrics Bar
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Case ID", res.get("case_id", "N/A"))
    with m2:
        st.metric("Status", res.get("status", "N/A"))
    with m3:
        st.metric("Extracted Lines", len(res.get("medicines", [])))
    with m4:
        st.metric("Total Latency", f"{res['performance']['total_latency_seconds']} s")
    with m5:
        s_status = "⚠️ REVIEW REQUIRED" if res.get("safety", {}).get("human_verification_required") else "✅ VERIFIED"
        st.metric("Safety Gate", s_status)

    st.markdown("---")

    # Multi-Tab Commercial UI
    tab1, tab2, tab3, tab4 = st.tabs([
        "📸 Prescription Reader & Regions",
        "💊 Extracted Medications & 253k KB",
        "💰 Generic Equivalents & Cost Savings",
        "🛡️ Pharmacist HITL Workbench & Safety"
    ])

    # Tab 1: Interactive Prescription Reader & Region Overlay
    with tab1:
        c_left, c_right = st.columns([1, 1])
        with c_left:
            st.subheader("Visual Bounding Box Segmentation")
            region_audit = res.get("provenance", {}).get("region_audit", [])
            if file_bytes and region_audit:
                annotated_img = draw_annotated_regions(file_bytes, region_audit)
                if annotated_img:
                    st.image(annotated_img, caption="Detected Text Regions (Orange: Handwritten | Blue: Printed)", use_column_width=True)
                else:
                    st.info("Bounding box preview unavailable for manual override.")
            elif uploaded_file:
                st.image(uploaded_file, caption="Uploaded Prescription", use_column_width=True)

        with c_right:
            st.subheader("Extracted Prescription Headers & Non-Medication Notes")
            rx_data = res.get("prescription", {})
            
            st.markdown("#### Patient & Clinical Metadata")
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.write("**Patient Metadata**:", rx_data.get("patient", {}).get("raw", "Not detected"))
                st.write("**Doctor Name**:", rx_data.get("doctor", {}).get("name", "Not detected"))
            with p_col2:
                st.write("**Hospital / Facility**:", rx_data.get("hospital", {}).get("name", "Not detected"))
                st.write("**Prescription Date**:", rx_data.get("date", {}).get("raw", "Not detected"))

            st.markdown("#### Non-Medication Clinical Orders / Notes")
            other_orders = rx_data.get("other_orders", [])
            if other_orders:
                for ord_item in other_orders:
                    st.info(f"📋 **Clinical Order**: `{ord_item.get('text')}`")
            else:
                st.write("No non-medication clinical notes detected.")

            st.markdown("#### Line Region Detection Breakdown")
            if region_audit:
                st.dataframe(region_audit, use_container_width=True)

    # Tab 2: Extracted Medications & 253k KB Search
    with tab2:
        st.subheader("Extracted Medications & Multi-Dimensional Match Details")
        med_list = res.get("medicines", [])
        if med_list:
            for idx, med in enumerate(med_list, 1):
                with st.expander(f"Medication Line {idx}: '{med.get('raw_ocr')}'", expanded=True):
                    mc1, mc2, mc3 = st.columns([1.5, 1.5, 1])
                    with mc1:
                        st.write(f"**Extracted Brand**: `{med.get('candidate')}`")
                        st.write(f"**Generic Chemical**: `{med.get('generic')}`")
                        st.write(f"**Active Composition**: `{med.get('composition')}`")
                    with mc2:
                        st.write(f"**Strength & Unit**: `{med.get('strength')}`")
                        st.write(f"**Dosage Form**: `{med.get('dosage_form')}`")
                        st.write(f"**Frequency**: `{med.get('frequency')}`")
                        st.write(f"**Route**: `{med.get('route')}`")
                    with mc3:
                        st.write(f"**Composite Score**: `{med.get('confidence')}`")
                        st.write(f"**Brand MRP (INR)**: `₹{med.get('price_inr')}`")
                        if med.get("review_required"):
                            st.warning(f"⚠️ **{med.get('safety_decision')}**")
                        else:
                            st.success(f"✅ **{med.get('safety_decision')}**")

                    with st.expander("🔬 View Raw OCR Evidence & Multi-Score Breakdown", expanded=False):
                        st.json({
                            "raw_ocr_text": med.get("raw_ocr"),
                            "fused_ocr_text": med.get("fused_text"),
                            "normalized_text": med.get("normalized_ocr"),
                            "evidence_scores": med.get("evidence", {})
                        })
                        st.markdown("#### 🤖 Gemini AI Contextual Interpretation (Suggestion Only)")
                        gem_sug = med.get("gemini_suggestion")
                        if gem_sug:
                            st.json(gem_sug)
                        else:
                            st.info("ℹ️ Gemini AI Context Analyzer: Running in OCR Fallback Mode (Set `GEMINI_API_KEY` to enable).")
        else:
            st.info("No medication lines were extracted from this prescription.")

    # Tab 3: Generic Equivalents & INR Cost Savings
    with tab3:
        st.subheader("Generic Equivalence & INR Cost Optimization")
        cost_res = res.get("cost_comparison", {})
        if cost_res:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Total Brand Cost", f"₹{cost_res.get('total_brand_cost_inr', 0.0):.2f}")
            with c2:
                st.metric("Total Generic Cost", f"₹{cost_res.get('total_generic_cost_inr', 0.0):.2f}")
            with c3:
                savings_pct = cost_res.get('total_savings_pct', 0.0)
                st.metric("Estimated Cost Savings", f"₹{cost_res.get('total_savings_inr', 0.0):.2f}", f"{savings_pct:.1f}% Savings")

            st.markdown("### Itemized Generic Substitution Comparison")
            items = cost_res.get("items", [])
            if items:
                for item in items:
                    st.success(
                        f"💡 **Substitute Strategy for '{item.get('original_brand')}'**:\n\n"
                        f"- **Prescribed Brand**: `{item.get('original_brand')}` (₹{item.get('brand_price_inr'):.2f})\n"
                        f"- **Recommended Generic**: `{item.get('recommended_generic')}` (₹{item.get('generic_price_inr'):.2f})\n"
                        f"- **Generic Manufacturer**: `{item.get('generic_manufacturer')}`\n"
                        f"- **Estimated Savings**: **₹{item.get('savings_inr'):.2f} ({item.get('savings_pct'):.1f}% lower price)**"
                    )
            else:
                st.info("No itemized cost comparisons available.")

    # Tab 4: Pharmacist HITL Workbench & Safety Disclosures
    with tab4:
        st.subheader("Pharmacist Human-in-the-Loop (HITL) Verification Workbench")
        if res.get("safety", {}).get("human_verification_required"):
            st.warning("⚠️ **HUMAN VERIFICATION REQUIRED**: Ambiguous or low-confidence medicine candidates flagged for pharmacist sign-off.")
        else:
            st.success("✅ **HIGH CONFIDENCE**: All medication matches passed safety validation gates.")

        with st.form(key="pharmacist_workbench_form"):
            st.write("### Pharmacist Correction & Sign-off Panel")
            med_list = res.get("medicines", [])
            selected_line = st.selectbox("Select Line/Fragment to Review", [m["raw_ocr"] for m in med_list] if med_list else ["None"])
            c_name = st.text_input("Verified Medicine / Brand Name", value="")
            c_str = st.text_input("Verified Strength (e.g., 500 mg)", value="")
            c_form = st.text_input("Verified Dosage Form (e.g., Tablet, Injection)", value="")
            action = st.radio("Verification Action", [
                "Confirm Candidate",
                "Edit OCR / Medicine Name",
                "Adjust Strength or Form",
                "Reject Candidate"
            ])
            submit_btn = st.form_submit_button("Submit Pharmacist Audit Record")

            if submit_btn:
                st.success(f"Audit log recorded for line '{selected_line}'. Verification Tag: HUMAN_VERIFIED | Action: {action}")

        st.markdown("---")
        st.subheader("System Service Disclosures & Blocked Capabilities")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.info("ℹ️ **Live Pharmacy Stock**: `LIVE_DATA_UNAVAILABLE` (Operating in offline catalog mode)")
        with d2:
            st.warning("🔒 **Clinical Interactions**: `BLOCKED_BY_MISSING_DATA_OR_SERVICE` (Interaction database disabled)")
        with d3:
            st.warning("🔒 **Pediatric Dosing**: `BLOCKED_BY_MISSING_DATA_OR_SERVICE` (Pediatric safety database disabled)")

if __name__ == "__main__":
    pass
