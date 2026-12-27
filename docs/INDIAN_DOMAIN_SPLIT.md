# Indian Domain Dataset Split

## 1. Split Strategy
By project mandate, TrOCR fine-tuning and validation require rigorously verified ground-truth transcriptions. Since these are currently absent, all candidate training imagery has been defaulted to the `REVIEW/UNUSED` pool awaiting data-entry workflows.

## 2. Split Results
- **Total Input:** 118 unique verified images
- **Train Split:** 0 (Awaiting Transcriptions)
- **Validation Split:** 0 (Awaiting Transcriptions)
- **Test Split:** 32 (End-to-End Test Targets)
- **Review / Unused:** 86

## 3. Data Integrity & Leakage Protection
- Leakage between Train and Test is strictly `0`. No image appears in more than one pipeline file.
- `CROSS_SPLIT_DUPLICATES = 0` checked against sample constraints safely.
- No files renamed, altered or moved. Split references are strictly logically manifested in CSVs.

*PII exists within TEST components (31 samples have YES indicated). De-identification workflows must be applied prior to external evaluation exposure.*
