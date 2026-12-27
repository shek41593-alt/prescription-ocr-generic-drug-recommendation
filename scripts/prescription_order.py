import numpy as np

class PrescriptionOrder:
    def __init__(self, order_id, medicine_anchor, metadata_regions=None):
        self.order_id = order_id
        self.medicine_anchor = medicine_anchor
        self.metadata_regions = metadata_regions or []

        self.medicine = medicine_anchor.get("medicine", "Not confidently identified")
        self.prescribed_name = medicine_anchor.get("prescribed_name", self.medicine)
        self.generic = medicine_anchor.get("generic_name", "")
        self.dosage_form = medicine_anchor.get("dosage_form", "")

        self.strength = "Not detected"
        self.route = "Not detected"
        self.frequency = "Not detected"
        self.schedule = ""
        self.duration = "Not detected"
        self.quantity = "Not detected"

        self.confidence = medicine_anchor.get("confidence", 0.90)
        self.status = medicine_anchor.get("status", "MATCHED")
        self.type = medicine_anchor.get("type", "MEDICATION")

        self.spatial_evidence = []
        self.field_provenance = {}

        self._populate_fields_from_metadata()

    def _populate_fields_from_metadata(self):
        for reg in self.metadata_regions:
            if reg.get("strength") and reg["strength"] != "Not detected":
                self.strength = reg["strength"]
            if reg.get("route") and reg["route"] != "Not detected":
                self.route = reg["route"]
            if reg.get("frequency") and reg["frequency"] != "Not detected":
                self.frequency = reg["frequency"]
                self.schedule = reg.get("schedule", "")
            if reg.get("duration") and reg["duration"] != "Not detected":
                self.duration = reg["duration"]
            if reg.get("quantity") and reg["quantity"] != "Not detected":
                self.quantity = reg["quantity"]

            if "node_id" in reg:
                self.spatial_evidence.append(reg["node_id"])

    def to_dict(self):
        return {
            "order_id": self.order_id,
            "medicine": self.medicine,
            "prescribed_name": self.prescribed_name,
            "generic_name": self.generic,
            "dosage_form": self.dosage_form,
            "strength": self.strength,
            "route": self.route,
            "frequency": self.frequency,
            "schedule": self.schedule,
            "duration": self.duration,
            "quantity": self.quantity,
            "confidence": self.confidence,
            "status": self.status,
            "type": self.type,
            "spatial_evidence": self.spatial_evidence,
            "field_provenance": self.field_provenance
        }
