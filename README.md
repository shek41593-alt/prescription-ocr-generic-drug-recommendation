# AI Prescription Reader & Analyzer

## Overview
A web-based, mobile-responsive application for reading, analyzing, and extracting structured information from medical prescriptions.

## Current Phase: Phase 1
**Phase 1 establishes the application foundation. OCR and ML functionality will be implemented in later phases.**

## Architecture
- **Frontend**: React & Tailwind CSS (PWA structure planned)
- **Backend**: Python & FastAPI
- **Database & Storage**: Abstractions created (Supabase ready).
- **ML**: Clean interface abstractions for image pipeline and recognition established (No heavy libraries installed yet).

## Security Notes
- No API keys committed.
- Logging masks sensitive data / no PII handling at this phase.
- Validated CORS boundaries restrict access to local domains.

## Local Setup

### Backend
Start the Python virtual environment and run the backend server.
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload
```

*Run Tests*: `pytest`

### Frontend
Install node modules and start the Vite development server.
```bash
cd frontend
npm install
npm run dev
```

*Note*: Ensure you create your own local `.env` files using `.env.example` if applicable.

## Future Phases
- Phase 2: Dataset Acquisition & Audit
- Phase 3: Baseline OCR Tests
- Phase 4: Model Specialization
