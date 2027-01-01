# Create a polished, repository-level README based on the public repository inspection
# and the verified project context. Avoid claiming unverified run commands/endpoints.
from pathlib import Path

readme = r'''# Retrieval-Augmented Generic Drug Recommendation with Multi-Layer Validation and Cost-Optimized Pharmacy Routing from Prescription Images

An OCR-assisted prescription understanding and medicine-information platform focused on converting prescription images into structured, reviewable medicine information. The project combines handwritten/printed text recognition, medicine-name normalization, pharmaceutical knowledge retrieval, validation layers, generic-medicine matching, and pharmacy/price comparison workflows.

> **Important:** This is an academic/research software project. It is not a medical device and must not be used to diagnose, prescribe, change a dose, or replace a licensed pharmacist or clinician. OCR output and medicine matches can be wrong. Every medicine, strength, dosage, frequency, duration, and substitution must be independently verified by a qualified professional before use.

---

## Table of contents

- [Project overview](#project-overview)
- [Problem statement](#problem-statement)
- [Objectives](#objectives)
- [End-to-end workflow](#end-to-end-workflow)
- [System architecture](#system-architecture)
- [Core modules](#core-modules)
- [OCR and recognition approach](#ocr-and-recognition-approach)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Data and model assets](#data-and-model-assets)
- [Evaluation and benchmark reporting](#evaluation-and-benchmark-reporting)
- [Local setup](#local-setup)
- [Running the application](#running-the-application)
- [Configuration and environment variables](#configuration-and-environment-variables)
- [API documentation](#api-documentation)
- [Validation, safety, and human review](#validation-safety-and-human-review)
- [Known limitations](#known-limitations)
- [Reproducibility and responsible data handling](#reproducibility-and-responsible-data-handling)
- [Development status](#development-status)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project overview

Handwritten prescriptions are difficult to interpret consistently because handwriting, abbreviations, image quality, document layout, and medicine naming conventions vary. A conventional OCR result alone is not sufficient for a medicine-related workflow: a visually plausible transcription may still identify the wrong drug, strength, or instruction.

This project explores a multi-stage approach:

1. Read a prescription image using OCR.
2. Preserve the raw recognition output for traceability.
3. Normalize and extract candidate medicine names and prescription fields.
4. Retrieve candidate medicine records from a pharmaceutical knowledge source.
5. Validate candidates using available medicine attributes and matching logic.
6. Present possible generic alternatives and available price information for review.
7. Support pharmacy comparison/ranking when location and availability data are available.
8. Route uncertain or conflicting results for human verification rather than silently accepting a prediction.

The intended result is a structured, explainable decision-support workflow—not an autonomous prescribing system.

## Problem statement

Manual interpretation of handwritten prescriptions can be time-consuming and error-prone. OCR systems may misread medicine names and clinically important details. Directly converting OCR text into a substitution recommendation is unsafe because similar-looking names can refer to different medicines, strengths, or formulations.

The project therefore treats recognition, medicine identification, validation, and recommendation as separate stages. A candidate should not be treated as verified merely because an OCR model produced a high-confidence string.

## Objectives

- Capture and preprocess prescription images for recognition.
- Support printed and handwritten medicine-text recognition.
- Extract medicine names and relevant prescription information from OCR output.
- Normalize noisy text and retrieve candidate medicine records.
- Validate candidate matches against pharmaceutical information such as available names, ingredients, strengths, and dosage forms.
- Surface generic alternatives and price comparisons only when supported by the available data.
- Support pharmacy availability and distance-based ranking when reliable location and stock data are present.
- Preserve traceability between source image, OCR output, normalized text, retrieved candidates, and validation decisions.
- Escalate uncertain or conflicting results for pharmacist/clinician review.

---

## End-to-end workflow

```mermaid
flowchart TD
    A[Prescription image] --> B[Image quality checks and preprocessing]
    B --> C[OCR recognition]
    C --> D[Raw OCR text]
    D --> E[Text cleanup and medicine-field extraction]
    E --> F[Medicine-name normalization]
    F --> G[Knowledge-base retrieval]
    G --> H[Candidate matching]
    H --> I[Multi-layer validation]
    I --> J{Sufficient evidence?}
    J -- No / uncertain --> K[Human verification]
    J -- Yes --> L[Verified candidate information]
    K --> L
    L --> M[Generic alternative lookup]
    M --> N[Price and pharmacy comparison]
    N --> O[Structured result for review]
```

### Processing stages

| Stage | Input | Main responsibility | Output |
|---|---|---|---|
| Image intake | Prescription image | Accept and inspect the image | Source image and metadata |
| Preprocessing | Source image | Improve readability and prepare image regions | OCR-ready image |
| OCR | OCR-ready image | Recognize printed/handwritten text | Raw OCR text and recognition metadata |
| Extraction | Raw OCR text | Identify medicine candidates and prescription fields | Structured candidate fields |
| Normalization | Extracted text | Standardize spelling/spacing and reduce OCR noise | Normalized medicine query |
| Retrieval | Normalized query | Find relevant medicine records | Candidate medicine records |
| Validation | Candidates and reference attributes | Check agreement across available evidence | Validation result and uncertainty |
| Generic lookup | Validated medicine identity | Find supported generic/ingredient equivalents | Alternative candidates |
| Cost/pharmacy analysis | Candidate alternatives and available listings | Compare supplied prices and pharmacy information | Ranked comparison |
| Review/output | Complete processing record | Show evidence, warnings, and unresolved fields | Reviewable result |

---

## System architecture

The project is organized around a client/application layer, a backend processing layer, and recognition/knowledge resources.

```mermaid
flowchart LR
    U[User] --> C[Web / Android client]
    C --> API[FastAPI backend]
    API --> IMG[Image processing]
    IMG --> OCR[OCR recognition pipeline]
    OCR --> EXT[Text extraction and normalization]
    EXT --> RET[Medicine knowledge retrieval]
    RET --> VAL[Multi-layer validation]
    VAL --> GEN[Generic medicine lookup]
    GEN --> PH[Price / pharmacy analysis]
    PH --> DB[(SQLite / persistence)]
    VAL --> REVIEW[Human review path]
    REVIEW --> OUT[Structured result]
    PH --> OUT
    OUT --> C
```

### Application components

- **Web interface:** React-based user-facing interface for interacting with the workflow and reviewing results.
- **Android client:** Kotlin-based mobile application component.
- **Backend:** Python and FastAPI services for request handling and processing integration.
- **Recognition layer:** OCR and image-processing components, including PaddleOCR and TrOCR-related code/assets.
- **Medicine intelligence:** Text normalization, candidate retrieval, pharmaceutical-data matching, and generic-medicine lookup.
- **Persistence:** SQLite-backed data persistence is present in the repository.
- **Evaluation and audit tooling:** Scripts, test assets, phase-specific work, and evaluation outputs support development and regression checks.

The exact runtime coupling and deployment topology can vary across development phases. Consult the source modules and configuration in the repository before treating this conceptual diagram as a production deployment specification.

---

## Core modules

### 1. Prescription image intake and preprocessing

Receives prescription images and prepares them for recognition. Image quality, skew, contrast, cropping, resolution, and layout can influence OCR output. Preprocessing should preserve the original image so that recognition results can be reviewed against the source.

### 2. OCR recognition

The repository contains PaddleOCR and TrOCR-related recognition work. The recognition layer is intended to handle both printed and handwritten prescription text. Different models and preprocessing paths may behave differently across image domains.

### 3. Text extraction and normalization

Converts raw OCR text into candidate medicine names and related fields. Normalization can address spacing, case, punctuation, and common OCR substitutions. Normalized text must remain linked to the raw OCR result; normalization is not proof that a medicine has been identified correctly.

### 4. Medicine knowledge retrieval

Uses medicine reference data to retrieve possible matches for a recognized medicine string. Candidate retrieval narrows the search space; it does not independently confirm the identity of a medicine.

### 5. Multi-layer validation

Checks retrieved candidates against the information available in the reference records. Relevant attributes may include medicine name, active ingredient, strength, dosage form, and other available fields. Missing or contradictory evidence should remain visible and should trigger review.

### 6. Generic medicine recommendation

Surfaces possible generic/ingredient-based alternatives when the source data supports the relationship. Similar names alone are not sufficient evidence of equivalence. Strength, formulation, route, release characteristics, and clinical suitability require professional verification.

### 7. Price and pharmacy comparison

The intended workflow compares available price and pharmacy information and can support distance-based ranking where valid location and availability data exist. Results depend on the freshness, completeness, and provenance of the supplied listings. A missing listing must not be interpreted as proof that a medicine is unavailable.

### 8. Human verification and result presentation

Uncertain OCR, ambiguous medicine matches, incomplete prescription fields, or conflicting validation evidence should be presented for human review. The system should preserve the original OCR output and explain why a candidate was selected or flagged.

---

## OCR and recognition approach

The repository includes work involving:

- **PaddleOCR** for OCR recognition and baseline processing.
- **TrOCR** (`microsoft/trocr-base-handwritten`) for handwritten text recognition and fine-tuning experiments.
- **RapidFuzz** and related text-matching techniques for approximate string matching and candidate alignment.
- Image preprocessing and region-oriented recognition experiments.
- OCR consensus/fallback and recognition-pipeline modules.

### TrOCR training configuration documented in the repository

The existing TrOCR-focused documentation describes the following training setup:

| Parameter | Documented value |
|---|---|
| Base model | `microsoft/trocr-base-handwritten` |
| Model interface | `VisionEncoderDecoderModel` and `TrOCRProcessor` |
| Image preprocessing | Proportional resize and white padding to `384 × 384` |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Learning rate | `5e-5` |
| Mixed precision | FP16 |
| Epochs | 5 |
| Maximum label length | 512 |
| Validation metrics | CER, WER, Exact Match |

The repository README describes a combined training set of 2,038 images, a validation set of 264 images, and an isolated Indian test set of 32 records for that particular TrOCR training workflow. These dataset figures describe the documented training setup; they should not be interpreted as the size of every dataset or as a verified result for the full end-to-end application.

### Recognition design principle

OCR confidence and medicine identity confidence are different concepts. A recognizer can be confident about a string and still produce the wrong medicine. The application therefore needs separate evidence for:

- text recognition quality;
- extracted-field completeness;
- candidate retrieval relevance;
- medicine-attribute agreement; and
- human verification status.

---

## Technology stack

The following technologies are represented in the project and its documented development context. Exact versions should be taken from the dependency and build files in the current checkout.

| Area | Technologies |
|---|---|
| Android client | Kotlin, Android tooling |
| Web client | React, JavaScript |
| Backend/API | Python, FastAPI |
| Persistence | SQLite |
| OCR | PaddleOCR, TrOCR |
| Text processing | NLP utilities, RapidFuzz |
| Model ecosystem | Hugging Face Transformers |
| Image processing | OpenCV and image-processing utilities |
| Version control | Git, Git LFS |
| Testing/evaluation | Python test scripts, evaluation manifests, CER, WER, Exact Match |

---

## Repository structure

The repository contains application code, OCR/model experiments, datasets and manifests, evaluation tools, test suites, and audit/development artifacts. The following is a high-level guide to the visible top-level organization; individual phase directories are retained as development and experiment history.

```text
.
├── backend/                 # Backend services and persistence
├── frontend/                # React web application
├── configs/                 # Configuration files
├── data/                    # Data, manifests, and supporting resources
├── docs/                    # Project documentation
├── evaluation/              # Evaluation scripts and benchmark assets
├── ml/
│   └── recognition/         # Recognition-related implementation
├── outputs/
│   └── trocr/               # TrOCR experiment outputs/checkpoints
├── best/                    # Selected model checkpoint
├── scripts/                 # Utility and workflow scripts
├── tests/                   # Test code
├── test/                    # Additional test resources
├── test_images/             # Test images
├── notebooks/               # Experiment notebooks
├── phase*/                  # Phase-wise development, training, audits,
│                            # validation, and integration artifacts
├── app.py                   # Root application entry point (inspect before use)
├── config.py                # Root configuration module
├── .env.example             # Example environment configuration
├── .gitattributes           # Git LFS attributes
├── .gitignore
└── README.md
```

> This tree is intentionally a navigational overview, not a promise that every directory is required to run the application. Several `phase*`, `outputs`, `debug`, and audit folders represent experimental history and should be treated separately from the minimal runtime path.

---

## Data and model assets

### Data

The repository includes data-related folders, manifests, test images, and phase-specific dataset artifacts. Data sources may have different licenses and redistribution conditions. Before reusing any dataset, inspect its original source, license, consent conditions, and permitted use.

Do not publish identifiable patient information. Prescription images can contain names, dates, contact details, addresses, provider information, and sensitive health information. Use appropriately de-identified and permission-cleared samples for public demonstrations.

### Model checkpoints and Git LFS

Large TrOCR checkpoints are tracked with Git LFS:

- `best/model.safetensors`
- `outputs/trocr/indian_domain_v1_real/checkpoint-smoke/model.safetensors`
- `outputs/trocr/indian_domain_v1_real_gpu/smoke_checkpoint/model.safetensors`

Git LFS must be installed before cloning/downloading the full model assets.

```bash
git lfs install
git clone https://github.com/shek41593-alt/prescription-ocr-generic-drug-recommendation.git
cd prescription-ocr-generic-drug-recommendation
git lfs pull
```

If the repository is cloned without Git LFS available, Git may check out pointer files instead of the actual model weights. Run `git lfs pull` after installing Git LFS.

---

## Evaluation and benchmark reporting

The project uses OCR evaluation concepts including:

- **Character Error Rate (CER):** character-level edit distance normalized by reference length.
- **Word Error Rate (WER):** word-level edit distance normalized by reference word count.
- **Exact Match:** proportion of predictions that match the reference under the benchmark's stated normalization rules.

For a reproducible comparison, report at least:

1. dataset/manifest identity and split;
2. reference transcription provenance;
3. image preprocessing configuration;
4. model/checkpoint identifier;
5. normalization rules;
6. number of evaluated samples;
7. successful and failed samples;
8. CER, WER, and Exact Match; and
9. hardware/runtime constraints and exceptions.

### Locked baseline result available from the project audit

A controlled baseline run was previously recorded on a locked set of 17 test images. The manifest SHA-256 was:

```text
457537EFE8F2703323EC39E387F99B880CEB69159EE0CFB7769843E63A3F1DC2
```

The recorded results were:

| Pipeline | CER | WER | Exact Match |
|---|---:|---:|---:|
| PaddleOCR FullPage | 0.6902 | 0.6767 | 29.41% (5/17) |
| Fusion Confidence Fallback | 0.9171 | 0.9978 | 0% |
| Fusion Lexicon-Aware Fallback | 0.9234 | 1.0011 | 0% |

**Interpretation and caveats**

- These are measured results from that specific controlled baseline run, not a claim about final production accuracy.
- The evaluation covered 17 images; the PaddleOCR row had 12 successful samples and 5 OpenCV memory errors in the recorded run. Exact Match is reported as recorded by the benchmark.
- The ground-truth text for this run was automatically annotated using PaddleOCR, so it is not equivalent to independently human-verified ground truth.
- TrOCR inference was blocked in that environment by a memory guard: the checkpoint was approximately 1.33 GB, while available RAM was approximately 1.7 GB and the guard required at least 2.5 GB.
- The result must not be compared directly with metrics from another dataset, split, annotation method, normalization procedure, or evaluation script.

Do not infer an accuracy percentage from CER or WER. Do not describe training epochs or an increasing accuracy/loss curve unless the corresponding training logs and evaluation protocol support those values.

---

## Local setup

The repository has multiple application and experiment components. The exact dependency versions and launch commands should be taken from the relevant manifests and scripts in the current revision. The commands below establish the common environment; they do not replace component-specific installation instructions.

### Prerequisites

- Git
- Git LFS
- Python version compatible with the backend dependency files
- Node.js and npm compatible with the frontend package manifest
- Android Studio only if building/running the Android client
- Adequate RAM and disk space for OCR models and datasets

### Clone the repository

```bash
git lfs install
git clone https://github.com/shek41593-alt/prescription-ocr-generic-drug-recommendation.git
cd prescription-ocr-generic-drug-recommendation
git lfs pull
```

### Backend environment

On Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies using the backend's checked-in dependency manifest, if present. For example, if the backend provides a `requirements.txt`:

```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

If the dependency file is located elsewhere, use that file instead. Do not install an arbitrary set of packages or mix experiment-specific dependencies into the runtime environment without checking the relevant manifest.

### Frontend environment

```bash
cd frontend
npm install
```

Use the scripts declared in `frontend/package.json` to start, test, and build the web application. The exact script names are project-version dependent.

### Environment configuration

Start from the example file:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux/macOS
cp .env.example .env
```

Review `.env.example` and the configuration modules to determine which values are required. Never commit real API keys, passwords, access tokens, private database credentials, or production secrets.

---

## Running the application

Because this repository contains multiple development phases and application components, verify the current entry points before running commands.

### Backend

Inspect the FastAPI application entry point and router registration under `backend/`. If the application object is exposed as `app` in a module named `main.py`, a typical launch command is:

```bash
uvicorn main:app --reload
```

Run this from the directory containing that module. Adjust the module path to match the actual backend entry point.

### Frontend

From `frontend/`, inspect `package.json` and use its declared development script. A common Vite-based command is:

```bash
npm run dev
```

Do not assume this command is available unless it appears in the package scripts.

### Android

Open the Android project/module in Android Studio, allow Gradle sync to complete, configure the backend base URL for the target device/emulator, and run the application on a suitable emulator or device. Confirm network permissions and API reachability before testing image upload.

### Model inference utilities

The repository's TrOCR-focused documentation describes these example commands:

```bash
python infer.py --image "path/to/prescription.jpeg"
python infer_folder.py --folder "path/to/directory"
python demo.py
```

Run these from the directory containing the scripts and only after installing their required model dependencies and making the intended checkpoint available. These are recognition utilities; they are not, by themselves, instructions for launching the complete web/mobile application.

---

## Configuration and environment variables

The root `.env.example` is the starting point for configuration. Review it before running the application and document the purpose of each variable in deployment-specific documentation.

For security, do not paste secret values into issues, logs, screenshots, README files, or public commits. If a secret was ever committed, deleting it from the latest version is not sufficient; rotate/revoke it and remove it from Git history where appropriate.

---

## API documentation

The backend is described as a FastAPI service. The exact routes, request schemas, response schemas, and authentication behavior must be taken from the current backend router definitions and OpenAPI schema.

When the backend is running, FastAPI projects commonly expose interactive documentation at:

- `/docs`
- `/redoc`
- `/openapi.json`

These paths are only available if the application has not disabled or relocated the corresponding FastAPI documentation endpoints. Do not treat any endpoint as implemented until it is confirmed in the running service or source code.

---

## Validation, safety, and human review

Medicine-related text extraction has a higher risk profile than ordinary document OCR. The following principles apply:

- Preserve the original prescription image and raw OCR text for auditability.
- Never silently replace a low-confidence or ambiguous medicine name.
- Keep OCR confidence separate from medicine-match confidence.
- Validate active ingredient, strength, dosage form, and release characteristics when the data is available.
- Treat missing or contradictory data as unresolved—not as a successful validation.
- Do not infer dosage, frequency, duration, route, or quantity from incomplete text.
- Do not recommend a substitution solely from fuzzy string similarity.
- Require qualified professional review before any medicine substitution or change to a prescription.
- Make data provenance and last-updated information visible for medicine, price, and pharmacy records.
- Avoid exposing patient data in logs, analytics, screenshots, test fixtures, or public datasets.

This repository is a research and engineering project. It does not provide medical advice and must not be used as the sole basis for a healthcare decision.

---

## Known limitations

- Handwriting varies substantially between prescribers and even within one prescription.
- Low resolution, blur, shadows, skew, compression, overlapping marks, and unusual layouts can reduce OCR quality.
- Similar medicine names can be confused by OCR and approximate text matching.
- Recognition quality does not guarantee correct medicine identification.
- Dataset size, domain coverage, annotation quality, and split design affect evaluation reliability.
- Some recorded baseline runs encountered memory-related failures; results must be reported with failure counts.
- Generic equivalence and clinical suitability cannot be established by name matching alone.
- Price and pharmacy rankings are only as reliable as the supplied listing, stock, location, and timestamp data.
- A local database or sample dataset may not reflect current market availability or prices.
- The full project should not be described as production-ready without current end-to-end, security, privacy, clinical-safety, and deployment validation.

---

## Reproducibility and responsible data handling

Before reproducing a result:

1. Check out the exact commit used for the experiment.
2. Verify the dataset manifest and its checksum.
3. Confirm the model checkpoint and preprocessing configuration.
4. Use the same reference transcription and normalization policy.
5. Record hardware, software versions, memory limits, and failed samples.
6. Keep training, validation, and test data isolated.
7. Do not tune against a protected test set.
8. Publish results with enough context for another researcher to interpret them.

Before redistributing data or model artifacts, confirm the relevant dataset/model licenses and permissions. Prescription records may contain sensitive personal and health information; public availability of a repository does not imply permission to redistribute those records.

---

## Development status

This repository contains the application components and a substantial history of OCR experimentation, model training, validation, regression testing, and hardening work. It should be considered an evolving academic/research implementation.

The following must be independently checked against the current source revision before describing the system as complete or production-ready:

- successful clean installation from a fresh clone;
- reproducible backend and frontend startup;
- Android build and device/emulator connectivity;
- end-to-end prescription upload and result flow;
- correctness of medicine-reference data and generic mappings;
- current price/stock data provenance;
- authentication, authorization, and secure file handling;
- privacy/de-identification of all public test data;
- clinically appropriate human-review controls; and
- automated test and deployment status.

## Contributing

Contributions that improve reproducibility, OCR evaluation, data provenance, validation transparency, accessibility, privacy, and test coverage are welcome.

Suggested contribution workflow:

1. Fork the repository.
2. Create a focused feature branch.
3. Add or update tests for behavior changes.
4. Document new configuration and data requirements.
5. Avoid committing secrets, private prescription images, generated caches, or unlicensed datasets.
6. Open a pull request describing the change and its validation.

## License

No license is asserted by this README. Unless a license file is present and explicitly covers the relevant files, the repository's source code and assets should not be assumed to be available for unrestricted reuse. Dataset and model licenses may differ from the project code license.

## Acknowledgements

The project builds on open-source OCR, computer-vision, NLP, and machine-learning ecosystems, including PaddleOCR, Hugging Face Transformers, and TrOCR. Refer to the original projects and model cards for their licenses, citation requirements, and usage conditions.

---

**Repository:** https://github.com/shek41593-alt/prescription-ocr-generic-drug-recommendation

**Project title:** Retrieval-Augmented Generic Drug Recommendation with Multi-Layer Validation and Cost-Optimized Pharmacy Routing from Prescription Images
'''
path = Path("/mnt/data/README.md")
path.write_text(readme, encoding="utf-8")
print(f"Created {path} ({path.stat().st_size:,} bytes)")
