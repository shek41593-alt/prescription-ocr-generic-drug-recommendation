# Architecture

## Proposed Tech Stack
- **Frontend**: React, Tailwind CSS, PWA support
- **Backend**: Python, FastAPI
- **ML**: PyTorch, Hugging Face Transformers, TrOCR, OpenCV, EasyOCR, Tesseract, RapidFuzz
- **Database**: PostgreSQL / Supabase
- **Auth & Storage**: Supabase Auth and Storage
- **Deployment**: Vercel (Frontend), Render/Railway (Backend)

## Proposed ML Architecture
1. Image Quality Assessment
2. Preprocessing
3. Text/Region Detection
4. Region Classification
5. OCR/HTR
6. Prescription Structure Parser
7. Medicine Candidate Extraction
8. Normalization & Knowledge-Base Matching
9. Human Verification

## Architecture Decisions
- **React/PWA**: Chosen for cross-platform accessibility and mobile-friendly camera flow without App Store overhead.
- **FastAPI**: Optimal for Python-based ML integrations and high-performance asynchronous API handling.
- **OpenCV**: Robust, standardized image processing and region detection base.
- **EasyOCR/Tesseract baselines**: Standard benchmarks to experimentally validate state-of-the-art models rather than assuming superiority.
- **TrOCR**: Primary candidate for handwritten text recognition research.
- **RapidFuzz**: High-speed, memory-efficient string matching for medicine normalization.
- **Supabase**: Full-featured backend-as-a-service minimizing infra boilerplate.

## Alternatives Considered
- PaddleOCR, pure CRNN, vision-language models (e.g., GPT-4V). Decisions will be driven strictly by Phase 1+ experimental outcomes, not theoretical preference.
