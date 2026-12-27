# Controlled Safe OCR Baseline Benchmark Report
**Execution Date:** 2026-10-19T22:13:20.057382  
**Test Manifest:** `E:\Trocr\phase44a_training_package\manifests\test_manifest_locked.csv`  
**Total Samples:** 17  
**Database Persistence Status:** `STRICTLY_READ_ONLY` (Unmodified: True)  

## 1. Blocked Configurations (Host RAM Constraint)
- **`TrOCR_LineSegmented`**: `BLOCKED`
  - **Description:** TrOCR + LineAwareRegionDetectorV2
  - **Reason:** Host free physical RAM (~1.7 GB) is insufficient to allocate the 1.33 GB TrOCR checkpoint (requires >= 2.5 GB). Loading omitted to protect host stability.
  - **Note:** This configuration was not evaluated as a completed OCR run. Its omission reflects host memory constraints, not recognition performance.

- **`TrOCR_DirectPage_Ablation`**: `BLOCKED`
  - **Description:** TrOCR Direct Page (Ablation Baseline)
  - **Reason:** Host free physical RAM (~1.7 GB) is insufficient to allocate the 1.33 GB TrOCR checkpoint (requires >= 2.5 GB). Loading omitted to protect host stability.
  - **Note:** This configuration was not evaluated as a completed OCR run. Its omission reflects host memory constraints, not recognition performance.

## 2. Operational Pipeline Metrics (Locked Test Set)
| Configuration | Successful | Failed | Exact Match | CER (Lower) | WER (Lower) | Mean Latency | Median Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PaddleOCR_FullPage** | 12/17 | 5 | 29.4% | **0.6902** | **0.6767** | 913.8 ms | 104.6 ms | 2764.8 ms |
| **Fusion_Confidence_Fallback** | 12/17 | 5 | 0.0% | **0.9171** | **0.9978** | 3403.1 ms | 485.8 ms | 12725.3 ms |
| **Fusion_LexiconAware_Fallback** | 12/17 | 5 | 0.0% | **0.9234** | **1.0011** | 3403.1 ms | 485.8 ms | 12725.3 ms |

## 3. Fallback Configuration Disclosure
> [!IMPORTANT]
> **Fallback Mode Notice:** Both `Fusion_Confidence_Fallback` and `Fusion_LexiconAware_Fallback` operated in single-model fallback mode because TrOCR was blocked by host RAM constraints. These results do **NOT** represent genuine two-model consensus or multi-model fusion; they reflect line-segmented PaddleOCR recognition with rule-based agreement selection and medical lexicon post-processing.

## 4. Exploratory Pharmacy Catalogue Lexical Retrieval
> **Notice:** Prescription database catalogue retrieval was strictly omitted per benchmark constraints (zero read or write operations against the prescription database).
