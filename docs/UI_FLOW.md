# UI Flow

## Application Workflow
1. **Home**
2. **Scan/Upload Prescription** (Camera / Image access)
3. **Image Quality Check**
4. **Analyze** -> **Processing** Phase
5. **Presentation**: Display prescription image alongside Extracted Information
6. **Candidates & Confidence Indicators**: Flag unverified text clearly.
7. **Verify / Edit / Reject**: Mandatory user gate.
8. **Verified View**: Opens up Generic info, Price Data, and Nearby Pharmacies.
9. **Save & History**: Archival interface.

## Separation of Concerns
The UI must use clear visual language to distinguish between:
- "Extracted from prescription"
- "Retrieved from medicine knowledge base"
- "Retrieved from external service" (prices, map/distance, etc.)

*Note: Pharmacy displays must clearly state they do not guarantee medicine inventory.*
