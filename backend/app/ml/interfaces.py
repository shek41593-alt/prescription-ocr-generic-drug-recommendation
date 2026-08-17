from abc import ABC, abstractmethod

class Preprocessor(ABC):
    @abstractmethod
    def process_image(self, image_data: bytes) -> bytes:
        pass

class TextDetector(ABC):
    @abstractmethod
    def detect_regions(self, image_data: bytes) -> list:
        pass

class OCRRecognizer(ABC):
    @abstractmethod
    def recognize_text(self, region_image: bytes) -> str:
        pass

class PrescriptionParser(ABC):
    @abstractmethod
    def parse_structure(self, raw_text: list) -> dict:
        pass

class MedicineMatcher(ABC):
    @abstractmethod
    def match_candidate(self, candidate_name: str) -> dict:
        pass
