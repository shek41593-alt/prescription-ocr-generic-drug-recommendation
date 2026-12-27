# INDIAN DOMAIN DUPLICATE AUDIT

## 1. Expected Count Reconciliation
- **EXPECTED_NEW_IMAGES**: 102
- **PHYSICAL_FILES**: 204
- **EXACT_DUPLICATE_FILES**: 86
- **UNIQUE_IMAGES**: 118
- **EXTRA_UNIQUE_IMAGES**: 16

## 2. Source/Provenance Analysis
The expected number of images was 102. An additional 16 unique images were found in the folder.
Cross-dataset check against the `data/processed` and `data/raw` directories verified that the extra 16 images are not part of the previously existing 2463 recognition corpus (0 cross-dataset exact matches found).

Since it is impossible to determine the exact origin of these 16 images directly from their file signatures without further manual or external context:
**Status of the 16 extra images**: UNKNOWN (Must be kept outside training)
**Intended 102 Images**: CONFIRMED (Present within the 118 unique images, along with 16 of unknown provenance).

## 3. Duplicate Groups
86 files in `data/indian_domain/raw/` are exact MD5 duplicates of other files within the same directory. The detailed breakdown is available in `results/indian_domain/duplicate_groups.csv`.

## 4. Cross-Dataset Match Results
- **Matches with 2463 Corpus or Other Datasets**: 0
No exact matches were found against any other registered datasets in `E:\Trocr\data\`.

## 5. Raw Data Protection
- **RAW_FILES_MODIFIED**: NO
- No models trained.
- No files renamed or deleted.
