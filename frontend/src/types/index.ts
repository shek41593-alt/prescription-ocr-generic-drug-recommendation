export interface CandidateEvidence {
    candidate_name: string;
    brand_name?: string;
    score: number;
    generic_name?: string;
    dosage_form?: string;
    strength?: string;
    mrp_inr?: number;
}

export interface AbbreviationAnalysis {
    raw_text: string;
    detected_abbreviations: Array<{
        token: string;
        abbreviation: string;
        possible_expansions: string[];
        domain_context: string;
        source: string;
        is_ambiguous: boolean;
        review_status: string;
    }>;
    suggested_expansion?: string;
    has_ambiguity: boolean;
    status: string;
    disclaimer?: string;
}

export interface AbbreviationRecord {
    id?: number;
    abbreviation: string;
    possible_expansions: string[];
    domain_context: string;
    language_regional_context?: string;
    source: string;
    review_status: string;
    is_ambiguous: boolean;
}

export interface DrugTerminologyRecord {
    id?: number;
    generic_name: string;
    brand_aliases: string[];
    spelling_variants: string[];
    strength?: string;
    dosage_form?: string;
    route?: string;
    external_id?: string;
    source: string;
}

export interface ClinicalConceptRecord {
    id?: number;
    concept_term: string;
    synonyms: string[];
    abbreviations?: string[];
    standard_id?: string;
    source: string;
    review_status: string;
}

export interface MedicationDTO {
    line_id?: string;
    medicine_name: string;
    medicine_name_as_written?: string;
    normalized_medicine_name?: string;
    detected_text?: string;
    generic_name?: string;
    brand_name?: string;
    brand_match?: string;
    composition?: string;
    dosage_form?: string;
    formulation?: string;
    strength?: string;
    dose_per_admin?: string;
    dosage?: string;
    route?: string;
    frequency?: string;
    frequency_code?: string;
    duration?: string;
    quantity?: string;
    special_instructions?: string[];
    unverified_instructions?: string[];
    recognition_confidence?: number;
    confidence_score: number;
    medicine_catalog_candidates?: CandidateEvidence[];
    possible_candidates?: CandidateEvidence[];
    cost_comparison?: any;
    safety_status?: string;
    status: 'EXTRACTED' | 'NEEDS_HUMAN_REVIEW' | 'VERIFIED';
    ocr_readability?: 'READABLE' | 'UNREADABLE';
    candidate_status?: string;
    decision_reason?: string;
    raw_ocr_text?: string;
    raw_ocr?: string;
    trocr_text?: string;
    paddle_text?: string;
    gemini_suggestion?: string;
    multi_ocr_consensus?: string;
    rxnorm_fda_enrichment?: any;
    abbreviation_analysis?: AbbreviationAnalysis;
}

export interface AuditRecord {
    scan_id: string;
    timestamp: string;
    reviewer_id: string;
    action: 'ACCEPT' | 'APPROVE' | 'CORRECT' | 'REJECT' | 'MARK_UNREADABLE';
    corrected_medicine_name?: string;
    corrected_strength?: string;
    corrected_dosage_form?: string;
    rejection_reason?: string;
    notes?: string;
}

export interface MultiModelPredictionMatrix {
    line_index: number;
    raw_detected_text: string;
    model_predictions: {
        donut_base: string;
        phi3_reader: string;
        trocr_vtr: string;
        paddle_ocr: string;
        gemini_pro_vision: string;
    };
    agreement_score: number;
    gemini_pro_validation: string;
    rxnorm_mapping_status: string;
}

export interface MultiModelConsensusData {
    status: string;
    execution_latency_ms: number;
    overall_consensus_score: number;
    consensus_grade: string;
    gemini_pro_validation_status: string;
    active_pipeline_models: Array<{
        name: string;
        architecture: string;
        weight: number;
        hub: string;
    }>;
    line_consensus_matrix: MultiModelPredictionMatrix[];
    latency_optimization_note: string;
}

export interface PrescriptionRecord {
    scan_id: string;
    timestamp: string;
    status: 'SUCCESS' | 'NEEDS_HUMAN_REVIEW' | 'VERIFIED_BY_PHARMACIST' | 'REJECTED_BY_PHARMACIST';
    processing_time_ms: number;
    overall_confidence: number;
    image_filename?: string;
    image_reference?: string;
    clinic_name?: string;
    patient_info?: { raw?: string; name?: string; age?: string; gender?: string };
    chief_complaints?: string[];
    other_clinical_notations?: string[];
    non_medication_advice?: string[];
    raw_ocr_lines?: string[];
    trocr_text_lines?: string[];
    paddle_text_lines?: string[];
    ocr_sources?: any[];
    medicines?: MedicationDTO[];
    medications?: MedicationDTO[];
    multimodel_consensus?: MultiModelConsensusData;
    needs_verification?: MedicationDTO[];
    other_medical_orders?: Array<{ order_name: string; raw_ocr_text?: string }>;
    unparsed_regions?: Array<{ id: string; text: string }>;
    safety_disclaimer: string;
    reviewer_decision?: AuditRecord;
}

export interface ComponentHealth {
    status: string;
    mode?: string;
    checkpoint?: string;
    protected?: boolean;
    model?: string | null;
    fallback_active?: boolean;
    records_count?: number;
    note?: string;
}

export interface SystemHealthResponse {
    status: string;
    service: string;
    environment: string;
    components: Record<string, ComponentHealth>;
}

export interface DashboardStats {
    timestamp: string;
    total_prescriptions_processed: number;
    pending_pharmacist_reviews: number;
    verified_prescriptions: number;
    rejected_prescriptions: number;
    average_pipeline_latency_ms: number;
    services: Record<string, string>;
    recent_activity: Array<{
        scan_id: string;
        patient_name?: string;
        clinic_name?: string;
        timestamp: string;
        status: string;
        medicines_count: number;
        safety_decision: string;
    }>;
}

export interface SelectedMedicineDetail {
    medicine_id: string;
    medicine_name: string;
    brand_name: string;
    generic_name: string;
    dosage_form: string;
    strength: string;
    pack_size: string;
    pack_quantity?: number | null;
    catalog_mrp_inr: number;
    selling_price_inr?: number | null;
    unit_price_inr?: number | null;
    classification: 'BRANDED' | 'GENERIC';
    classification_reason: string;
    manufacturer: string;
    price_source: string;
    price_checked_at: string;
    availability_status: string;
    live_provider_status: string;
}

export interface VerifiedAlternative {
    medicine_id: string;
    medicine_name: string;
    brand_name: string;
    generic_name: string;
    dosage_form: string;
    strength: string;
    pack_size: string;
    pack_quantity?: number | null;
    catalog_mrp_inr: number;
    selling_price_inr?: number | null;
    unit_price_inr?: number | null;
    manufacturer: string;
    classification: 'BRANDED' | 'GENERIC';
    is_generic: boolean;
    equivalence_status: string;
    pharmacist_review_required: boolean;
    clinical_notes: string;
    price_source: string;
    price_checked_at: string;
    savings_inr?: number | null;
    savings_percentage?: number | null;
    savings_status: string;
}

export interface PotentialSavingsSummary {
    savings_inr?: number | null;
    savings_percentage?: number | null;
    status: string;
    best_alternative_name?: string | null;
    best_alternative_brand?: string | null;
    best_alternative_mrp_inr?: number | null;
    notice: string;
}

export interface LivePricingProviderStatus {
    configured: boolean;
    provider_name: string;
    status: string;
    message: string;
}

export interface PharmacyPriceItem {
    pharmacy_name: string;
    medicine: string;
    catalog_mrp_inr: number;
    selling_price_inr?: number | null;
    estimated_discount_price_inr: number;
    stock_status: string;
    live_inventory_status: string;
    is_generic_store?: boolean;
    pack_quantity?: number | null;
    price_source?: string;
    price_checked_at?: string;
}

export interface PharmacyPricesResponse {
    status: string;
    medicine_query?: string;
    comparison_mode: 'BRANDED_VS_GENERIC' | 'GENERIC_COMPARABILITY';
    selected_medicine?: SelectedMedicineDetail;
    verified_alternatives?: VerifiedAlternative[];
    best_alternative?: VerifiedAlternative | null;
    potential_savings?: PotentialSavingsSummary;
    live_pricing_provider?: LivePricingProviderStatus;
    price_comparison_status: string;
    live_inventory_status: string;
    currency: string;
    disclaimer: string;
    results: PharmacyPriceItem[];
}

export interface NearbyPharmacyItem {
    id: string;
    name: string;
    type: 'JAN_AUSHADHI' | 'RETAIL_CHAIN' | 'COMMUNITY_CHEMIST' | '24X7_STORE';
    type_label: string;
    badge: string;
    is_generic_store: boolean;
    address: string;
    distance_km: number;
    estimated_reach_time: string;
    operating_hours: string;
    is_open_now: boolean;
    phone: string;
    stock_status: string;
    recommended_formulation?: string;
    maps_navigation_url: string;
    latitude: number;
    longitude: number;
}

export interface OnlinePlatformLink {
    platform_id: string;
    platform_name: string;
    tagline: string;
    logo_badge: string;
    brand_search_url: string;
    generic_search_url: string;
    delivery_estimate: string;
    discount_badge: string;
    rating: number;
    accent_color: string;
    features: string[];
}

export interface NearbyPharmaciesResponse {
    status: string;
    medicine_analyzed: {
        medicine_name: string;
        brand_name: string;
        generic_name: string;
        classification: string;
        recommended_generic_alternative?: string | null;
        catalog_mrp_inr: number;
    };
    user_location: {
        latitude: number;
        longitude: number;
        location_name: string;
        location_status: string;
        radius_km: number;
    };
    nearby_pharmacies_count: number;
    nearby_pharmacies: NearbyPharmacyItem[];
    online_platforms: OnlinePlatformLink[];
    retrieved_at: string;
}
