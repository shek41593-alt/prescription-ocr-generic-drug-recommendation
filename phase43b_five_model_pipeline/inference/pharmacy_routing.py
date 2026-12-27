class PharmacyRoutingModule:
    def __init__(self):
        pass

    def route(self, validated_medicine, user_location=None):
        # Strict non-fabrication compliance
        return {
            "pharmacy_options": [],
            "recommended_pharmacy": None,
            "routing_status": "PHARMACY_DATA_UNAVAILABLE",
            "message": "Live pharmacy location and inventory database is not connected. Routing disabled."
        }
