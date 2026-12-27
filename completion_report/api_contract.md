# FastAPI Backend & Android Retrofit API Contract

## 1. REST Endpoints
- `POST /api/v1/prescriptions/scan` (Multipart Image Upload)
- `GET /api/v1/prescriptions/{scan_id}/status` (Query Scan Status)
- `POST /api/v1/prescriptions/{scan_id}/review` (Pharmacist Review Submission)

---

## 2. Android Client Parity
- Verified key-for-key compatibility with `PrescriptionScanResponseDto.kt` in `E:\Android-Prescription`.
- Android connectivity configuration: Emulator uses `http://10.0.2.2:8000/api/v1/`, physical devices use host IP.
