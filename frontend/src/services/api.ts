import {
    PrescriptionRecord,
    SystemHealthResponse,
    DashboardStats,
    AuditRecord,
    PharmacyPricesResponse,
    NearbyPharmaciesResponse
} from '../types';
import { getStoredToken } from './auth';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/v1';

function getHeaders(extraHeaders: Record<string, string> = {}): Record<string, string> {
    const headers: Record<string, string> = { ...extraHeaders };
    const token = getStoredToken();
    if (token) {
        headers['Authorization'] = `Bearer ${token}`;
    }
    return headers;
}

async function safeFetch(url: string, options: RequestInit = {}): Promise<Response> {
    try {
        return await fetch(url, options);
    } catch (err: any) {
        // Fallback 1: If relative path failed, try direct 127.0.0.1:8000
        if (url.startsWith('/api/')) {
            try {
                return await fetch(`http://127.0.0.1:8000${url}`, options);
            } catch (err2) {
                try {
                    return await fetch(`http://localhost:8000${url}`, options);
                } catch (err3) { }
            }
        }
        // Fallback 2: If localhost failed, try 127.0.0.1
        if (url.includes('localhost:8000')) {
            const fallbackUrl = url.replace('localhost:8000', '127.0.0.1:8000');
            try {
                return await fetch(fallbackUrl, options);
            } catch (fallbackErr) { }
        }
        console.error(`Network fetch failed for ${url}:`, err);
        throw new Error(`Unable to connect to backend server at ${url}. Please ensure FastAPI is running on port 8000.`);
    }
}

export async function checkBackendHealth(): Promise<boolean> {
    try {
        const res = await safeFetch(`${API_BASE_URL}/health`);
        return res.ok;
    } catch {
        return false;
    }
}

export async function getSystemHealth(): Promise<SystemHealthResponse> {
    const res = await safeFetch(`${API_BASE_URL}/system/health`, { headers: getHeaders() });
    if (!res.ok) throw new Error('Failed to fetch system health');
    return res.json();
}

export async function getDashboardStats(): Promise<DashboardStats> {
    const res = await safeFetch(`${API_BASE_URL}/dashboard/stats`, { headers: getHeaders() });
    if (!res.ok) throw new Error('Failed to fetch dashboard stats');
    return res.json();
}

export async function listPrescriptions(status?: string): Promise<{ count: number; prescriptions: PrescriptionRecord[] }> {
    const url = status ? `${API_BASE_URL}/prescriptions?status=${encodeURIComponent(status)}` : `${API_BASE_URL}/prescriptions`;
    const res = await safeFetch(url, { headers: getHeaders() });
    if (!res.ok) throw new Error('Failed to list prescriptions');
    return res.json();
}

export async function getPrescription(scanId: string): Promise<PrescriptionRecord> {
    const res = await safeFetch(`${API_BASE_URL}/prescriptions/${scanId}`, { headers: getHeaders() });
    if (!res.ok) throw new Error(`Failed to fetch prescription '${scanId}'`);
    return res.json();
}

export function getPrescriptionImageUrl(scanId: string): string {
    const token = getStoredToken();
    return token
        ? `${API_BASE_URL}/prescriptions/${scanId}/image?token=${encodeURIComponent(token)}`
        : `${API_BASE_URL}/prescriptions/${scanId}/image`;
}

export async function scanPrescription(file: File): Promise<PrescriptionRecord> {
    const formData = new FormData();
    formData.append('file', file);

    const res = await safeFetch(`${API_BASE_URL}/prescriptions/scan`, {
        method: 'POST',
        headers: getHeaders(),
        body: formData
    });

    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Upload failed' }));
        throw new Error(err.detail || 'Scan execution failed');
    }

    return res.json();
}

export const uploadPrescription = scanPrescription;

export async function submitHumanReview(
    scanId: string,
    payload: {
        reviewer_id: string;
        action: string;
        corrected_medicine_name?: string;
        corrected_strength?: string;
        corrected_dosage_form?: string;
        rejection_reason?: string;
        notes?: string;
    }
): Promise<{ status: string; scan_id: string; review_recorded: boolean; is_duplicate_submission?: boolean; audit_record: AuditRecord }> {
    const res = await safeFetch(`${API_BASE_URL}/prescriptions/${scanId}/review`, {
        method: 'POST',
        headers: getHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(payload)
    });

    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: 'Review submission failed' }));
        throw new Error(err.detail || 'Review submission failed');
    }

    return res.json();
}

export async function searchMedicineCatalog(query: string): Promise<any> {
    const res = await safeFetch(`${API_BASE_URL}/medicines/search?q=${encodeURIComponent(query)}`, { headers: getHeaders() });
    if (!res.ok) throw new Error('Medicine catalog search failed');
    return res.json();
}

export async function getPharmacyPrices(medicineName?: string): Promise<PharmacyPricesResponse> {
    const url = medicineName ? `${API_BASE_URL}/pharmacies/prices?medicine_name=${encodeURIComponent(medicineName)}` : `${API_BASE_URL}/pharmacies/prices`;
    const res = await safeFetch(url, { headers: getHeaders() });
    if (!res.ok) throw new Error('Pharmacy prices fetch failed');
    return res.json();
}

export async function getNearbyPharmacies(
    lat?: number | null,
    lon?: number | null,
    medicineName?: string,
    radiusKm: number = 5.0
): Promise<NearbyPharmaciesResponse> {
    const params = new URLSearchParams();
    if (lat !== undefined && lat !== null) params.append('lat', lat.toString());
    if (lon !== undefined && lon !== null) params.append('lon', lon.toString());
    if (medicineName) params.append('medicine_name', medicineName);
    params.append('radius_km', radiusKm.toString());

    const url = `${API_BASE_URL}/pharmacies/nearby?${params.toString()}`;
    const res = await safeFetch(url, { headers: getHeaders() });
    if (!res.ok) throw new Error('Nearby pharmacies fetch failed');
    return res.json();
}

export async function listAuditLogs(scanId?: string): Promise<{ count: number; audit_logs: AuditRecord[] }> {
    const url = scanId ? `${API_BASE_URL}/audit/logs?scan_id=${encodeURIComponent(scanId)}` : `${API_BASE_URL}/audit/logs`;
    const res = await safeFetch(url, { headers: getHeaders() });
    if (!res.ok) throw new Error('Audit logs fetch failed');
    return res.json();
}

export async function loginUser(username: string = 'pharmacist1', password: string = 'password123'): Promise<any> {
    const res = await safeFetch(`${API_BASE_URL}/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password })
    });
    if (!res.ok) throw new Error('Login failed');
    return res.json();
}
