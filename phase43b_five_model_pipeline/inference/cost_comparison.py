class CostComparisonModule:
    def __init__(self):
        pass

    def evaluate(self, validated_medicine):
        # Strict non-fabrication compliance
        if not validated_medicine or validated_medicine.get("validation_status") != "MATCHED_WITH_CONFIDENCE":
            return {
                "reference_medicine": validated_medicine.get("medicine_text") if validated_medicine else None,
                "generic_options": [],
                "price_options": [],
                "lowest_cost_option": None,
                "currency": "INR",
                "data_source": "NONE",
                "status": "PRICE_DATA_UNAVAILABLE"
            }

        return {
            "reference_medicine": validated_medicine.get("matched_brand"),
            "generic_options": [],
            "price_options": [],
            "lowest_cost_option": None,
            "currency": "INR",
            "data_source": "NO_LIVE_PRICING_DATABASE_CONNECTED",
            "status": "PRICE_DATA_UNAVAILABLE"
        }
