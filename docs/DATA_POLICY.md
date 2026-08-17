# Data Policy & Integrity Rules

## Core Principles
1. **Immutability of Source Data**: Original prescription images must never be modified. Ground-truth files must never be automatically overwritten by model predictions.
2. **Provenance**: External datasets and external medicine/price records must retain full provenance, including source URL, license, and retrieval/update date.
3. **Data Segmentation**: Raw OCR text must remain logically and structurally separated from normalized OCR, matched medicines, verified medicines, and KB information.
4. **No Synthetic Misrepresentation**: No fake pharmaceutical or clinical information is to be represented as real-world data. Demonstration prices must not be presented as current market prices.
