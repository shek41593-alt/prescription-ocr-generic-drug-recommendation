# Indian Domain Annotation via Local OCR

## Overview
Replaces the mock AI generator with a completely localization-bound integration with `PaddleOCR`. The OCR pipeline runs explicitly on the client's local system without dialing out to any cloud endpoints (like Google Cloud Vision, Azure, or OpenAI), strictly assuring data sovereignty and compliance.

## Pre-Installation
In order to correctly utilize the OCR logic, local systems must have installed the OCR package accurately:
```bash
pip install paddlepaddle
pip install paddleocr
```
*(If errors persist around numpy versions, an older configuration `numpy<2` might be required).*

## Core Functions
The script initializes the Paddle model, intercepts any non-test image being opened for review, caches the image inference locally, and sets up UI fields for:
- Standard `ai_suggested_transcription`
- Quality scoring in the background

## Testing Results 
Three (3) distinct records were successfully verified locally via the `--test` execution parameter proving that the OCR successfully interfaces with the standard annotation UI without exposing protected end-to-end data.
