"""
Unified Region Annotation Schema Definition & Validation
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple
import json

SUPPORTED_REGION_TYPES = [
    "HANDWRITTEN",
    "PRINTED",
    "MEDICINE",
    "DOSAGE",
    "FREQUENCY",
    "DURATION",
    "PATIENT_INFO",
    "DOCTOR_INFO",
    "HOSPITAL_INFO",
    "DIAGNOSIS",
    "INSTRUCTION",
    "SIGNATURE",
    "OTHER",
    "UNKNOWN"
]

SUPPORTED_TEXT_TYPES = ["LINE", "WORD", "BLOCK", "KEY_VALUE"]

@dataclass
class RegionAnnotation:
    region_id: str
    bbox: Tuple[int, int, int, int]  # [x1, y1, x2, y2]
    region_type: str
    text_type: str = "LINE"
    transcription: Optional[str] = None
    source_dataset: str = "UNKNOWN"
    confidence: float = 1.0

    def __post_init__(self):
        if self.region_type not in SUPPORTED_REGION_TYPES:
            raise ValueError(f"Invalid region_type: {self.region_type}")
        if self.text_type not in SUPPORTED_TEXT_TYPES:
            raise ValueError(f"Invalid text_type: {self.text_type}")

@dataclass
class DocumentRegionSchema:
    image_id: str
    image_path: str
    width: int
    height: int
    regions: List[RegionAnnotation] = field(default_factory=list)

    @property
    def region_count(self) -> int:
        return len(self.regions)

    def __len__(self) -> int:
        return len(self.regions)

    def __getitem__(self, idx: int) -> RegionAnnotation:
        return self.regions[idx]

    def __iter__(self):
        return iter(self.regions)

    def to_dict(self):
        return asdict(self)

    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), indent=indent)

