# API Plan

## Overview
The REST architecture will be powered by Python/FastAPI to seamlessly interconnect the PyTorch ML engine with the React Frontend. Supabase handles database ORM and storage mapping.

## Extracted Workflow Endpoints
- **Upload / Quality**: `/api/v1/analyze/quality`
- **OCR / Candidate Extraction**: `/api/v1/analyze/extract`
- **Database Normalization**: `/api/v1/medicines/match`
- **Pharmacy Discovery (Geo)**: `/api/v1/pharmacies/nearby`
- **User Verification Sync**: `/api/v1/prescriptions/{id}/verify`
