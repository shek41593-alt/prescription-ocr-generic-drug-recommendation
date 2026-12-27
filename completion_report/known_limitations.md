# System Capabilities, Disclosures & Operational Boundaries

## 1. Product Classification
- **Classification**: `PRODUCT_READY_WITH_HUMAN_VERIFICATION`
- **Clinical Notice**: System is a pharmacist decision-support tool. It is **NOT** authorized for autonomous medical prescribing.

---

## 2. Feature Availability Matrix

| Feature / Service | Status | Disclosure |
|---|---|---|
| Live Pharmacy Inventory API | `LIVE_DATA_UNAVAILABLE` | Live stock and pharmacy routing APIs are disconnected. |
| Clinical Drug Interactions | `BLOCKED_BY_MISSING_DATA_OR_SERVICE` | Clinical interaction database is not integrated. |
| Pediatric Dose Validation | `BLOCKED_BY_MISSING_DATA_OR_SERVICE` | Dose safety database is not integrated. |
| CPU Inference Overhead | Mean Warm Execution: ~1.57s | Initial model loading overhead per process: ~45s. |
