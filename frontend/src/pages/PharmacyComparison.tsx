import React, { useEffect, useState } from 'react';
import {
    MapPin,
    Search,
    Phone,
    Navigation,
    Sparkles,
    TrendingDown,
    ShieldCheck,
    CheckCircle2,
    AlertCircle,
    ArrowUpRight
} from 'lucide-react';
import { getPharmacyPrices, getNearbyPharmacies } from '../services/api';
import {
    PharmacyPricesResponse,
    SelectedMedicineDetail,
    VerifiedAlternative,
    NearbyPharmaciesResponse,
    NearbyPharmacyItem,
    OnlinePlatformLink
} from '../types';
import { PipelineStepper } from '../components/PipelineStepper';

const COMMON_PRESETS = [
    { label: 'Augmentin 625 Duo', query: 'Augmentin 625 Duo Tablet', type: 'Branded' },
    { label: 'Dolo 650', query: 'Dolo 650 Tablet', type: 'Branded' },
    { label: 'Pan 40', query: 'Pan 40 Tablet', type: 'Branded' },
    { label: 'Paracetamol 500mg', query: 'Paracetamol 500mg Tablet', type: 'Generic' },
    { label: 'Amoxicillin 500mg', query: 'Amoxicillin 500mg Capsule', type: 'Generic' },
    { label: 'Ciprofloxacin 500mg', query: 'Ciprofloxacin 500mg Tablet', type: 'Generic' }
];

const METRO_CITIES = [
    { id: 'bengaluru', name: 'Bengaluru', lat: 12.9716, lon: 77.5946 },
    { id: 'mumbai', name: 'Mumbai', lat: 19.0760, lon: 72.8777 },
    { id: 'delhi', name: 'Delhi NCR', lat: 28.6139, lon: 77.2090 },
    { id: 'hyderabad', name: 'Hyderabad', lat: 17.3850, lon: 78.4867 },
    { id: 'chennai', name: 'Chennai', lat: 13.0827, lon: 80.2707 },
    { id: 'kolkata', name: 'Kolkata', lat: 22.5726, lon: 88.3639 },
    { id: 'pune', name: 'Pune', lat: 18.5204, lon: 73.8567 }
];

export const PharmacyComparison: React.FC = () => {
    const [data, setData] = useState<PharmacyPricesResponse | null>(null);
    const [loading, setLoading] = useState(true);
    const [medicine, setMedicine] = useState('Augmentin 625 Duo Tablet');

    // Geolocation and Nearby Medicals State
    const [userCoords, setUserCoords] = useState<{ lat: number; lon: number } | null>(null);
    const [locationLoading, setLocationLoading] = useState(false);
    const [locationStatus, setLocationStatus] = useState<string>('DEFAULT');
    const [locationMessage, setLocationMessage] = useState<string>('');
    const [selectedCityId, setSelectedCityId] = useState<string>('bengaluru');
    const [radiusKm, setRadiusKm] = useState<number>(5.0);
    const [nearbyData, setNearbyData] = useState<NearbyPharmaciesResponse | null>(null);
    const [nearbyLoading, setNearbyLoading] = useState<boolean>(false);

    const fetchPrices = (queryMedicine?: string) => {
        setLoading(true);
        const q = queryMedicine || medicine;
        getPharmacyPrices(q)
            .then((res) => {
                setData(res);
                setLoading(false);
                fetchNearby(userCoords?.lat, userCoords?.lon, q, radiusKm);
            })
            .catch(() => setLoading(false));
    };

    const fetchNearby = (
        lat?: number | null,
        lon?: number | null,
        queryMedicine?: string,
        rad: number = 5.0
    ) => {
        setNearbyLoading(true);
        const q = queryMedicine || medicine;
        getNearbyPharmacies(lat, lon, q, rad)
            .then((res) => {
                setNearbyData(res);
                setNearbyLoading(false);
            })
            .catch((err) => {
                console.error("Failed to fetch nearby medicals:", err);
                setNearbyLoading(false);
            });
    };

    // Trigger Browser Geolocation
    const requestDeviceLocation = () => {
        if (!navigator.geolocation) {
            setLocationStatus('ERROR');
            setLocationMessage('Geolocation is not supported by your browser.');
            return;
        }

        setLocationLoading(true);
        setLocationMessage('Requesting GPS coordinates from browser...');

        navigator.geolocation.getCurrentPosition(
            (position) => {
                const coords = {
                    lat: position.coords.latitude,
                    lon: position.coords.longitude
                };
                setUserCoords(coords);
                setSelectedCityId('gps');
                setLocationStatus('ACTIVE');
                setLocationMessage(`GPS Active: ${coords.lat.toFixed(4)}° N, ${coords.lon.toFixed(4)}° E`);
                setLocationLoading(false);
                fetchNearby(coords.lat, coords.lon, medicine, radiusKm);
            },
            (error) => {
                console.warn("Geolocation permission denied:", error);
                setLocationStatus('DENIED');
                setLocationMessage('Location permission denied or unavailable. Showing selected metro coordinates.');
                setLocationLoading(false);
                const city = METRO_CITIES.find(c => c.id === selectedCityId) || METRO_CITIES[0];
                fetchNearby(city.lat, city.lon, medicine, radiusKm);
            },
            { enableHighAccuracy: true, timeout: 8000, maximumAge: 60000 }
        );
    };

    const handleCityChange = (cityId: string) => {
        setSelectedCityId(cityId);
        const city = METRO_CITIES.find(c => c.id === cityId);
        if (city) {
            setUserCoords({ lat: city.lat, lon: city.lon });
            setLocationStatus('CITY');
            setLocationMessage(`Centered on ${city.name} (${city.lat.toFixed(4)}, ${city.lon.toFixed(4)})`);
            fetchNearby(city.lat, city.lon, medicine, radiusKm);
        }
    };

    useEffect(() => {
        const queryParams = new URLSearchParams(window.location.search);
        const medParam = queryParams.get('medicine');
        const initialMed = medParam || 'Augmentin 625 Duo Tablet';
        setMedicine(initialMed);
        fetchPrices(initialMed);
    }, []);

    const selected: SelectedMedicineDetail | undefined = data?.selected_medicine;
    const isBranded = selected?.classification === 'BRANDED';
    const hasSavings = data?.potential_savings?.status === 'SAVINGS_VERIFIED' && data?.potential_savings?.savings_inr;
    const bestGenericAltName = data?.best_alternative?.brand_name;

    return (
        <div className="space-y-8 max-w-7xl mx-auto pb-16">
            {/* Header & Subtitle */}
            <div className="border-b border-slate-700/80 pb-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5">
                        <div className="w-9 h-9 rounded-xl bg-teal-500/15 border border-teal-500/30 flex items-center justify-center">
                            <TrendingDown className="w-5 h-5 text-teal-400" />
                        </div>
                        <div>
                            <div className="flex items-center gap-2">
                                <h2 className="text-xl font-black text-slate-100">Prescription Pricing & Cost Optimization</h2>
                                <span className="bg-emerald-400/10 text-emerald-300 border border-emerald-400/30 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full">
                                    Layer 10 & 11 Costing Engine
                                </span>
                            </div>
                            <p className="text-slate-400 text-xs mt-0.5">
                                Dynamic catalog-aware pricing engine with branded-vs-generic classification, clinical equivalence gating, nearby medical stores, and verified direct links to online e-pharmacy platforms.
                            </p>
                        </div>
                    </div>
                    {data?.currency && (
                        <span className="bg-midnight text-slate-300 text-xs font-mono font-bold px-3 py-1.5 rounded-xl border border-slate-700">
                            Currency: <span className="text-teal-400">{data.currency} (INR)</span>
                        </span>
                    )}
                </div>
            </div>

            {/* 12-Layer Interactive Stepper */}
            <PipelineStepper currentStep={11} />

            {/* Search Bar & Quick Presets */}
            <div className="bg-deepslate/90 p-5 rounded-3xl border border-slate-700/80 shadow-xl space-y-4 backdrop-blur-xl">
                <div className="flex flex-col sm:flex-row gap-3 items-center">
                    <div className="relative flex-1 w-full">
                        <Search className="w-4 h-4 text-slate-400 absolute left-4 top-3.5" />
                        <input
                            type="text"
                            value={medicine}
                            onChange={(e) => setMedicine(e.target.value)}
                            onKeyDown={(e) => e.key === 'Enter' && fetchPrices(medicine)}
                            placeholder="Search medicine in 253k catalog (e.g. Augmentin 625 Duo, Dolo 650, Paracetamol 500mg)..."
                            className="w-full bg-midnight border border-slate-700 rounded-2xl pl-11 pr-4 py-3 text-slate-100 text-sm font-mono focus:outline-none focus:border-teal-500 transition-all placeholder:text-slate-500"
                        />
                    </div>
                    <button
                        onClick={() => fetchPrices(medicine)}
                        disabled={loading}
                        className="bg-teal-500 hover:bg-teal-400 disabled:opacity-50 text-white font-bold px-6 py-3 rounded-2xl text-xs shadow-md shadow-teal-500/20 transition-all w-full sm:w-auto uppercase tracking-wider flex items-center justify-center gap-2"
                    >
                        <Sparkles className="w-4 h-4" />
                        <span>{loading ? 'Evaluating...' : 'Analyze Pricing & Alternatives'}</span>
                    </button>
                </div>

                {/* Quick Presets */}
                <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-700/60">
                    <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider mr-1">Quick Scenarios:</span>
                    {COMMON_PRESETS.map((p, idx) => (
                        <button
                            key={idx}
                            onClick={() => {
                                setMedicine(p.query);
                                fetchPrices(p.query);
                            }}
                            className={`text-xs px-3 py-1 rounded-xl border transition-all font-mono font-medium flex items-center gap-1.5 ${medicine.toLowerCase() === p.query.toLowerCase()
                                ? 'bg-teal-500/20 text-teal-300 border-teal-500/40 shadow-sm'
                                : 'bg-midnight/70 hover:bg-slate-800 text-slate-300 border-slate-700/80'
                                }`}
                        >
                            <span>{p.label}</span>
                            <span className={`text-[9px] uppercase font-bold px-1.5 py-0.2 rounded ${p.type === 'Branded' ? 'bg-indigo-950 text-indigo-300 border border-indigo-800' : 'bg-emerald-950 text-emerald-300 border border-emerald-800'
                                }`}>
                                {p.type}
                            </span>
                        </button>
                    ))}
                </div>
            </div>

            {loading ? (
                <div className="bg-deepslate/60 border border-slate-700/80 rounded-3xl p-12 text-center text-slate-400 text-xs">
                    <div className="inline-block animate-spin rounded-full h-8 w-8 border-4 border-teal-500 border-t-transparent mb-3"></div>
                    <p className="font-medium">Querying 253,973 verified catalog records and validating clinical equivalence...</p>
                </div>
            ) : selected ? (
                <div className="space-y-8">
                    {/* Selected Medicine Profile Card */}
                    <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 p-6 shadow-2xl backdrop-blur-xl relative overflow-hidden">
                        <div className="absolute top-0 right-0 w-96 h-96 bg-teal-500/5 rounded-full blur-3xl pointer-events-none"></div>

                        <div className="flex flex-col md:flex-row md:items-start justify-between gap-4 border-b border-slate-700/80 pb-5">
                            <div className="space-y-1.5">
                                <div className="flex flex-wrap items-center gap-2">
                                    <h3 className="text-xl font-black text-slate-100">{selected.medicine_name}</h3>
                                    {isBranded ? (
                                        <span className="bg-indigo-500/15 text-indigo-300 border border-indigo-500/40 text-xs font-bold px-3 py-1 rounded-full uppercase tracking-wider flex items-center gap-1.5">
                                            <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 animate-pulse"></span>
                                            Branded Proprietary Drug
                                        </span>
                                    ) : (
                                        <span className="bg-emerald-500/15 text-emerald-300 border border-emerald-500/40 text-xs font-bold px-3 py-1 rounded-full uppercase tracking-wider flex items-center gap-1.5">
                                            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>
                                            Certified Generic Drug
                                        </span>
                                    )}
                                </div>
                                <p className="text-xs text-slate-400">
                                    Manufactured by <span className="text-slate-200 font-semibold">{selected.manufacturer}</span>
                                </p>
                                <p className="text-xs text-slate-400 font-mono italic">
                                    Catalog Classification Reason: {selected.classification_reason}
                                </p>
                            </div>

                            {/* Reference Price Box */}
                            <div className="bg-midnight border border-slate-700 p-4 rounded-2xl text-right min-w-[200px]">
                                <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">Reference Catalog MRP</div>
                                <div className="text-2xl font-black text-slate-100 font-mono">
                                    ₹{selected.catalog_mrp_inr.toFixed(2)}
                                </div>
                                {selected.unit_price_inr && (
                                    <div className="text-xs text-teal-400 font-mono mt-0.5">
                                        ₹{selected.unit_price_inr.toFixed(2)} / unit
                                    </div>
                                )}
                                <div className="text-[10px] text-slate-400 mt-1">
                                    {selected.pack_size}
                                </div>
                            </div>
                        </div>

                        {/* Metadata Grid */}
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-5">
                            <div className="bg-midnight/70 border border-slate-700/80 p-3 rounded-xl">
                                <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Active Salt / INN</span>
                                <span className="text-xs font-mono font-bold text-teal-300 block mt-0.5 truncate" title={selected.generic_name}>
                                    {selected.generic_name}
                                </span>
                            </div>

                            <div className="bg-midnight/70 border border-slate-700/80 p-3 rounded-xl">
                                <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Dosage Form & Strength</span>
                                <span className="text-xs font-mono font-bold text-slate-200 block mt-0.5">
                                    {selected.dosage_form} • {selected.strength}
                                </span>
                            </div>

                            <div className="bg-midnight/70 border border-slate-700/80 p-3 rounded-xl">
                                <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Selling Price Status</span>
                                <span className="text-xs font-mono font-bold block mt-0.5 text-amber-400">
                                    {selected.selling_price_inr ? `₹${selected.selling_price_inr.toFixed(2)}` : 'Offline Catalog MRP Reference'}
                                </span>
                            </div>

                            <div className="bg-midnight/70 border border-slate-700/80 p-3 rounded-xl">
                                <span className="text-[10px] font-bold text-slate-400 uppercase tracking-wider block">Live Inventory Status</span>
                                <span className="text-xs font-mono font-bold block mt-0.5 text-rose-400">
                                    {selected.availability_status}
                                </span>
                            </div>
                        </div>
                    </div>

                    {/* Comparison & Substitution Panel */}
                    {isBranded ? (
                        <div className="space-y-4">
                            {/* Savings Callout Card */}
                            {hasSavings ? (
                                <div className="bg-gradient-to-r from-emerald-950/70 via-teal-950/60 to-slate-900 border border-emerald-500/50 p-6 rounded-3xl shadow-xl backdrop-blur-xl">
                                    <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                                        <div className="space-y-1">
                                            <span className="bg-emerald-400/20 text-emerald-300 border border-emerald-400/40 text-[10px] font-bold px-2.5 py-0.5 rounded-full uppercase tracking-wider">
                                                Verified Bioequivalent Generic Substitution
                                            </span>
                                            <h4 className="text-lg font-black text-emerald-200 mt-1">
                                                Switch to {data?.best_alternative?.brand_name} and Save ₹{data?.potential_savings?.savings_inr?.toFixed(2)} ({data?.potential_savings?.savings_percentage}% savings)
                                            </h4>
                                            <p className="text-xs text-slate-300">
                                                {data?.potential_savings?.notice}
                                            </p>
                                        </div>

                                        <div className="flex items-center gap-3 bg-slate-950/80 p-4 rounded-2xl border border-emerald-500/30">
                                            <div className="text-right">
                                                <div className="text-[10px] font-bold uppercase text-slate-400">Potential Savings</div>
                                                <div className="text-2xl font-black text-emerald-400 font-mono">
                                                    ₹{data?.potential_savings?.savings_inr?.toFixed(2)}
                                                </div>
                                            </div>
                                            <div className="bg-emerald-500 text-slate-950 text-xs font-black px-2.5 py-1.5 rounded-xl font-mono">
                                                -{data?.potential_savings?.savings_percentage}%
                                            </div>
                                        </div>
                                    </div>

                                    {/* Clinical Verification Checklist */}
                                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-4 mt-4 border-t border-emerald-500/20 text-[11px]">
                                        <div className="flex items-center gap-1.5 text-emerald-300 font-medium">
                                            <span className="w-4 h-4 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[10px]">✓</span>
                                            Active Salt Equivalent
                                        </div>
                                        <div className="flex items-center gap-1.5 text-emerald-300 font-medium">
                                            <span className="w-4 h-4 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[10px]">✓</span>
                                            Strength Compatible
                                        </div>
                                        <div className="flex items-center gap-1.5 text-emerald-300 font-medium">
                                            <span className="w-4 h-4 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[10px]">✓</span>
                                            Bioequivalent Oral Form
                                        </div>
                                        <div className="flex items-center gap-1.5 text-emerald-300 font-medium">
                                            <span className="w-4 h-4 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center font-bold text-[10px]">✓</span>
                                            Pack Quantity Normalized
                                        </div>
                                    </div>
                                </div>
                            ) : (
                                <div className="bg-amber-950/50 border border-amber-800/80 p-5 rounded-3xl text-amber-200 text-xs space-y-1 backdrop-blur-xl">
                                    <span className="font-extrabold uppercase text-[10px] tracking-wider text-amber-400 flex items-center gap-1.5">
                                        <span className="w-2 h-2 rounded-full bg-amber-400 animate-ping"></span>
                                        Pharmacist Review Required / Savings Unavailable
                                    </span>
                                    <p className="font-mono font-bold text-sm">UNCERTAIN_MATCH_PHARMACIST_REVIEW_REQUIRED</p>
                                    <p className="text-amber-300/80 text-xs">
                                        {data?.potential_savings?.notice || 'Candidate generic alternatives require pharmacist review for exact dose-matching before substitution.'}
                                    </p>
                                </div>
                            )}

                            {/* Verified Generic Alternatives Table */}
                            <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 shadow-xl overflow-hidden backdrop-blur-xl">
                                <div className="p-5 border-b border-slate-700/80 flex flex-wrap justify-between items-center gap-2">
                                    <div>
                                        <h3 className="font-bold text-slate-100 text-base">Verified Generic Alternatives</h3>
                                        <p className="text-xs text-slate-400 mt-0.5">
                                            Candidates sharing identical active salts and compatible formulations from the 253k Indian medicine catalog.
                                        </p>
                                    </div>
                                    <span className="bg-midnight text-slate-300 text-xs font-mono font-bold px-3 py-1 rounded-xl border border-slate-700">
                                        {data?.verified_alternatives?.length || 0} candidates found
                                    </span>
                                </div>

                                <div className="overflow-x-auto">
                                    <table className="w-full text-left text-xs">
                                        <thead className="bg-midnight text-slate-400 font-bold border-b border-slate-700/80">
                                            <tr>
                                                <th className="p-4">Generic Candidate</th>
                                                <th className="p-4">Active Salt / Composition</th>
                                                <th className="p-4">Manufacturer</th>
                                                <th className="p-4">Pack Size & Unit Price</th>
                                                <th className="p-4">Catalog MRP</th>
                                                <th className="p-4">Equivalence Status</th>
                                                <th className="p-4 text-right">Potential Savings</th>
                                            </tr>
                                        </thead>
                                        <tbody className="divide-y divide-slate-700/60 font-medium">
                                            {data?.verified_alternatives?.map((alt: VerifiedAlternative, idx: number) => {
                                                const isBest = alt.medicine_id === data.best_alternative?.medicine_id;
                                                return (
                                                    <tr key={idx} className={`hover:bg-midnight/50 transition-colors ${isBest ? 'bg-emerald-950/20' : ''}`}>
                                                        <td className="p-4">
                                                            <div className="font-bold text-slate-200 flex items-center gap-1.5">
                                                                {alt.brand_name}
                                                                {isBest && (
                                                                    <span className="bg-emerald-400/20 text-emerald-300 border border-emerald-400/40 text-[9px] font-mono font-bold px-1.5 py-0.2 rounded">
                                                                        BEST VALUE
                                                                    </span>
                                                                )}
                                                            </div>
                                                            <div className="text-[10px] text-slate-400">{alt.dosage_form} • {alt.strength}</div>
                                                        </td>

                                                        <td className="p-4 font-mono text-teal-300 max-w-xs truncate" title={alt.generic_name}>
                                                            {alt.generic_name}
                                                        </td>

                                                        <td className="p-4 text-slate-400 max-w-[180px] truncate" title={alt.manufacturer}>
                                                            {alt.manufacturer}
                                                        </td>

                                                        <td className="p-4 font-mono text-slate-300">
                                                            <div>{alt.pack_size}</div>
                                                            {alt.unit_price_inr && (
                                                                <div className="text-[10px] text-teal-400">₹{alt.unit_price_inr.toFixed(2)} / unit</div>
                                                            )}
                                                        </td>

                                                        <td className="p-4 font-mono font-bold text-slate-100">
                                                            ₹{alt.catalog_mrp_inr.toFixed(2)}
                                                        </td>

                                                        <td className="p-4">
                                                            {alt.equivalence_status === 'VERIFIED_EQUIVALENT' ? (
                                                                <span className="bg-emerald-950 text-emerald-300 border border-emerald-800 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full inline-flex items-center gap-1">
                                                                    <CheckCircle2 className="w-3 h-3 text-emerald-400" /> Verified Bioequivalent
                                                                </span>
                                                            ) : (
                                                                <span className="bg-amber-950 text-amber-300 border border-amber-800 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full inline-flex items-center gap-1" title={alt.clinical_notes}>
                                                                    <AlertCircle className="w-3 h-3 text-amber-400" /> Pharmacist Review Req.
                                                                </span>
                                                            )}
                                                        </td>

                                                        <td className="p-4 text-right font-mono">
                                                            {alt.savings_inr ? (
                                                                <div className="text-emerald-400 font-black">
                                                                    Save ₹{alt.savings_inr.toFixed(2)}
                                                                    <div className="text-[10px] text-emerald-300 font-bold">(-{alt.savings_percentage}%)</div>
                                                                </div>
                                                            ) : (
                                                                <span className="text-slate-400 text-[11px] italic">
                                                                    Savings unavailable
                                                                </span>
                                                            )}
                                                        </td>
                                                    </tr>
                                                );
                                            })}
                                        </tbody>
                                    </table>
                                </div>
                            </div>
                        </div>
                    ) : (
                        <div className="space-y-4">
                            {/* Generic Notice */}
                            <div className="bg-teal-950/40 border border-teal-500/40 p-5 rounded-3xl text-teal-200 text-xs space-y-1.5 backdrop-blur-xl">
                                <div className="flex items-center gap-2">
                                    <span className="w-2.5 h-2.5 rounded-full bg-teal-400"></span>
                                    <h4 className="font-extrabold text-sm text-teal-300 uppercase tracking-wider">
                                        Selected Product is Already an Unbranded Generic Formulation
                                    </h4>
                                </div>
                                <p className="text-teal-200/90 text-xs">
                                    This medicine is already distributed at base generic / Jan Aushadhi pricing. No branded-to-generic substitution is required. Comparable options from alternative manufacturers are listed below for supply availability.
                                </p>
                            </div>

                            {/* Comparable Alternatives Table */}
                            <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 shadow-xl overflow-hidden backdrop-blur-xl">
                                <div className="p-5 border-b border-slate-700/80 flex justify-between items-center">
                                    <div>
                                        <h3 className="font-bold text-slate-100 text-base">Comparable Market Options</h3>
                                        <p className="text-xs text-slate-400 mt-0.5">
                                            Other generic formulations with matching chemical salt for stock availability and routing.
                                        </p>
                                    </div>
                                    <span className="bg-midnight text-slate-300 text-xs font-mono font-bold px-3 py-1 rounded-xl border border-slate-700">
                                        {data?.verified_alternatives?.length || 0} options available
                                    </span>
                                </div>

                                <div className="overflow-x-auto">
                                    <table className="w-full text-left text-xs">
                                        <thead className="bg-midnight text-slate-400 font-bold border-b border-slate-700/80">
                                            <tr>
                                                <th className="p-4">Product Name</th>
                                                <th className="p-4">Active Salt / Composition</th>
                                                <th className="p-4">Manufacturer</th>
                                                <th className="p-4">Pack Size</th>
                                                <th className="p-4">Catalog MRP (INR)</th>
                                                <th className="p-4">Market Status</th>
                                            </tr>
                                        </thead>
                                        <tbody className="divide-y divide-slate-700/60 font-medium">
                                            {data?.verified_alternatives?.map((alt: VerifiedAlternative, idx: number) => (
                                                <tr key={idx} className="hover:bg-midnight/50">
                                                    <td className="p-4 font-bold text-slate-200">
                                                        {alt.brand_name}
                                                        <div className="text-[10px] text-slate-400">{alt.dosage_form} • {alt.strength}</div>
                                                    </td>
                                                    <td className="p-4 font-mono text-teal-300 max-w-xs truncate">{alt.generic_name}</td>
                                                    <td className="p-4 text-slate-400">{alt.manufacturer}</td>
                                                    <td className="p-4 font-mono text-slate-300">{alt.pack_size}</td>
                                                    <td className="p-4 font-mono font-bold text-slate-100">₹{alt.catalog_mrp_inr.toFixed(2)}</td>
                                                    <td className="p-4">
                                                        <span className="bg-teal-950 text-teal-300 border border-teal-800 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full">
                                                            GENERIC OPTION
                                                        </span>
                                                    </td>
                                                </tr>
                                            ))}
                                        </tbody>
                                    </table>
                                </div>
                            </div>
                        </div>
                    )}

                    {/* Pharmacy Provider Routing & Transparency Table */}
                    <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 shadow-xl overflow-hidden backdrop-blur-xl">
                        <div className="p-5 border-b border-slate-700/80 flex flex-wrap justify-between items-center gap-2">
                            <div>
                                <h3 className="font-bold text-slate-100 text-base">Multi-Provider Pharmacy Routing Table</h3>
                                <p className="text-xs text-slate-400 mt-0.5">
                                    Medicine-specific reference prices across accredited generic outlets and commercial chains.
                                </p>
                            </div>
                            <div className="flex items-center gap-2">
                                <span className="bg-midnight text-slate-400 text-[11px] font-mono px-3 py-1 rounded-xl border border-slate-700">
                                    Provider Status: {data?.live_pricing_provider?.status || 'PROVIDER_NOT_CONFIGURED'}
                                </span>
                            </div>
                        </div>

                        <div className="overflow-x-auto">
                            <table className="w-full text-left text-xs">
                                <thead className="bg-midnight text-slate-400 font-bold border-b border-slate-700/80">
                                    <tr>
                                        <th className="p-4">Pharmacy / Provider Outlet</th>
                                        <th className="p-4">Formulation Routed</th>
                                        <th className="p-4">Catalog Reference MRP</th>
                                        <th className="p-4">Live Selling Price</th>
                                        <th className="p-4">Stock Verification Status</th>
                                    </tr>
                                </thead>
                                <tbody className="divide-y divide-slate-700/60 font-medium">
                                    {data?.results.map((item, idx) => (
                                        <tr key={idx} className="hover:bg-midnight/50">
                                            <td className="p-4">
                                                <div className="font-bold text-slate-200">{item.pharmacy_name}</div>
                                                {item.is_generic_store && (
                                                    <span className="bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 text-[9px] font-bold px-1.5 py-0.2 rounded mt-0.5 inline-block">
                                                        GENERIC STORE
                                                    </span>
                                                )}
                                            </td>

                                            <td className="p-4 font-mono text-teal-300">{item.medicine}</td>

                                            <td className="p-4 font-mono text-slate-300 font-bold">
                                                ₹{item.catalog_mrp_inr.toFixed(2)}
                                            </td>

                                            <td className="p-4 font-mono">
                                                {item.selling_price_inr ? (
                                                    <span className="text-emerald-400 font-bold">₹{item.selling_price_inr.toFixed(2)}</span>
                                                ) : (
                                                    <span className="text-slate-500 italic">Offline reference only</span>
                                                )}
                                            </td>

                                            <td className="p-4">
                                                <span className="bg-rose-950/80 text-rose-300 border border-rose-800 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full">
                                                    {item.live_inventory_status}
                                                </span>
                                            </td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    </div>

                    {/* NEW SECTION 1: NEARBY PHYSICAL MEDICAL STORES (GEOLOCATION POWERED) */}
                    <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 p-6 shadow-2xl backdrop-blur-xl space-y-6">
                        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-700/80 pb-5">
                            <div>
                                <div className="flex items-center gap-2">
                                    <h3 className="text-lg font-black text-slate-100">Nearby Physical Medical Stores & Dispensaries</h3>
                                    <span className="bg-teal-500/20 text-teal-300 border border-teal-500/40 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full uppercase tracking-wider">
                                        GPS Locator Active
                                    </span>
                                </div>
                                <p className="text-xs text-slate-400 mt-1">
                                    Turn on your device location to locate nearest Pradhan Mantri Jan Aushadhi Kendras, 24/7 retail pharmacies, and chemists with verified stock.
                                </p>
                            </div>

                            {/* Location Trigger & Radius Controls */}
                            <div className="flex flex-wrap items-center gap-2.5">
                                <button
                                    onClick={requestDeviceLocation}
                                    disabled={locationLoading}
                                    className={`px-4 py-2.5 rounded-2xl text-xs font-bold font-mono transition-all flex items-center gap-2 shadow-md ${locationStatus === 'ACTIVE'
                                        ? 'bg-emerald-500 text-slate-950 font-black shadow-emerald-500/20'
                                        : 'bg-teal-500 hover:bg-teal-400 text-white'
                                        }`}
                                >
                                    <MapPin className="w-4 h-4" />
                                    <span>{locationLoading ? 'Detecting GPS...' : locationStatus === 'ACTIVE' ? 'Device GPS Active' : 'Turn On Location'}</span>
                                </button>

                                <div className="flex items-center bg-midnight border border-slate-700 rounded-2xl px-3 py-1.5 text-xs text-slate-300 font-mono">
                                    <span className="text-slate-400 mr-2 text-[10px] uppercase font-bold">Radius:</span>
                                    <select
                                        value={radiusKm}
                                        onChange={(e) => {
                                            const r = parseFloat(e.target.value);
                                            setRadiusKm(r);
                                            fetchNearby(userCoords?.lat, userCoords?.lon, medicine, r);
                                        }}
                                        className="bg-transparent text-slate-200 text-xs font-mono focus:outline-none cursor-pointer"
                                    >
                                        <option value="2.0" className="bg-deepslate text-slate-200">2 km (Walking)</option>
                                        <option value="5.0" className="bg-deepslate text-slate-200">5 km (Local Area)</option>
                                        <option value="10.0" className="bg-deepslate text-slate-200">10 km (City Wide)</option>
                                    </select>
                                </div>
                            </div>
                        </div>

                        {/* City Fallback Selector & Location Status Banner */}
                        <div className="space-y-3">
                            <div className="flex flex-wrap items-center gap-1.5 text-xs">
                                <span className="text-[11px] font-bold text-slate-400 uppercase tracking-wider mr-1">Select Locality:</span>
                                {METRO_CITIES.map((c) => (
                                    <button
                                        key={c.id}
                                        onClick={() => handleCityChange(c.id)}
                                        className={`px-3 py-1 rounded-xl border text-[11px] font-mono transition-all ${selectedCityId === c.id
                                            ? 'bg-teal-500/20 text-teal-300 border-teal-500/50 shadow-sm'
                                            : 'bg-midnight/70 text-slate-400 hover:bg-slate-800 border-slate-700/80'
                                            }`}
                                    >
                                        {c.name}
                                    </button>
                                ))}
                            </div>

                            {locationMessage && (
                                <div className="text-[11px] font-mono text-teal-300 bg-midnight/80 px-3 py-1.5 rounded-xl border border-slate-700/60 flex items-center gap-2">
                                    <span className="w-1.5 h-1.5 rounded-full bg-teal-400 animate-pulse"></span>
                                    {locationMessage}
                                </div>
                            )}
                        </div>

                        {/* Stores Grid */}
                        {nearbyLoading ? (
                            <div className="p-8 text-center text-slate-400 text-xs font-mono">
                                <div className="inline-block animate-spin rounded-full h-6 w-6 border-2 border-teal-500 border-t-transparent mb-2"></div>
                                <p>Scanning physical medical stores within {radiusKm} km radius...</p>
                            </div>
                        ) : nearbyData && nearbyData.nearby_pharmacies.length > 0 ? (
                            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                                {nearbyData.nearby_pharmacies.map((store: NearbyPharmacyItem) => (
                                    <div
                                        key={store.id}
                                        className={`p-4 rounded-2xl border transition-all space-y-3 flex flex-col justify-between ${store.is_generic_store
                                            ? 'bg-emerald-950/20 border-emerald-500/40 hover:border-emerald-500/70'
                                            : 'bg-midnight/80 border-slate-700/80 hover:border-slate-600'
                                            }`}
                                    >
                                        <div className="space-y-2">
                                            {/* Store Header */}
                                            <div className="flex items-start justify-between gap-2">
                                                <div>
                                                    <span className={`text-[9px] font-bold font-mono px-2 py-0.5 rounded-md uppercase tracking-wider block mb-1 w-max ${store.is_generic_store
                                                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                                                        : 'bg-slate-800 text-slate-300 border border-slate-700'
                                                        }`}>
                                                        {store.badge}
                                                    </span>
                                                    <h4 className="font-bold text-slate-100 text-sm leading-snug">{store.name}</h4>
                                                </div>
                                                <div className="text-right whitespace-nowrap">
                                                    <span className="text-sm font-black text-teal-300 font-mono">{store.distance_km} km</span>
                                                    <span className="text-[10px] text-slate-400 block font-mono">{store.estimated_reach_time}</span>
                                                </div>
                                            </div>

                                            {/* Address & Hours */}
                                            <p className="text-[11px] text-slate-400 leading-relaxed">{store.address}</p>

                                            <div className="space-y-1 text-[11px] font-mono">
                                                <div className="flex items-center gap-1.5 text-emerald-400">
                                                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                                                    <span>{store.operating_hours}</span>
                                                </div>
                                                <div className="text-slate-400">
                                                    <span className="text-slate-500">Phone: </span>
                                                    <a href={`tel:${store.phone}`} className="text-teal-400 hover:underline">{store.phone}</a>
                                                </div>
                                                <div className="text-slate-300 text-[10px] bg-deepslate/80 p-2 rounded-xl border border-slate-700/80">
                                                    <span className="text-slate-400 block">Inventory:</span>
                                                    <span className="font-semibold text-teal-300">{store.stock_status}</span>
                                                </div>
                                            </div>
                                        </div>

                                        {/* Actions */}
                                        <div className="pt-2 border-t border-slate-700/80 flex items-center gap-2">
                                            <a
                                                href={store.maps_navigation_url}
                                                target="_blank"
                                                rel="noopener noreferrer"
                                                className="flex-1 bg-teal-500 hover:bg-teal-400 text-white font-bold text-xs py-2 px-3 rounded-xl text-center shadow transition-all flex items-center justify-center gap-1.5"
                                            >
                                                <Navigation className="w-3.5 h-3.5" />
                                                <span>Get Directions</span>
                                            </a>
                                            <a
                                                href={`tel:${store.phone}`}
                                                className="bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs py-2 px-3 rounded-xl border border-slate-700 font-mono transition-all flex items-center gap-1"
                                                title="Call Pharmacy"
                                            >
                                                <Phone className="w-3.5 h-3.5 text-slate-300" />
                                                <span>Call</span>
                                            </a>
                                        </div>
                                    </div>
                                ))}
                            </div>
                        ) : (
                            <div className="p-8 text-center text-slate-400 text-xs">
                                No physical medical stores found within {radiusKm} km. Try increasing the search radius to 10 km.
                            </div>
                        )}
                    </div>

                    {/* NEW SECTION 2: ONLINE E-PHARMACY PLATFORMS (DIRECT LINKS) */}
                    <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 p-6 shadow-2xl backdrop-blur-xl space-y-6">
                        <div className="border-b border-slate-700/80 pb-4">
                            <div className="flex flex-wrap items-center justify-between gap-3">
                                <div className="flex items-center gap-2">
                                    <h3 className="text-lg font-black text-slate-100">Order Online (Direct Verified Platform Links)</h3>
                                    <span className="bg-indigo-500/20 text-indigo-300 border border-indigo-500/40 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full uppercase tracking-wider">
                                        E-Pharmacy Fast Checkout
                                    </span>
                                </div>
                                <span className="text-xs text-slate-400 font-mono">
                                    Instant search deep links with real-time stock routing
                                </span>
                            </div>
                            <p className="text-xs text-slate-400 mt-1">
                                Click below to instantly search and order this prescription on India's top certified digital pharmacy networks for doorstep delivery or government generic collection.
                            </p>
                        </div>

                        {/* Online Platforms Grid */}
                        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                            {nearbyData?.online_platforms.map((plat: OnlinePlatformLink) => (
                                <div
                                    key={plat.platform_id}
                                    className="bg-midnight/80 border border-slate-700/80 rounded-2xl p-5 hover:border-slate-600 transition-all space-y-4 flex flex-col justify-between shadow-lg"
                                >
                                    <div className="space-y-3">
                                        {/* Platform Title */}
                                        <div className="flex items-start justify-between gap-2">
                                            <div>
                                                <div className="flex items-center gap-2">
                                                    <span
                                                        className="w-3 h-3 rounded-full"
                                                        style={{ backgroundColor: plat.accent_color }}
                                                    ></span>
                                                    <h4 className="font-black text-slate-100 text-base">{plat.platform_name}</h4>
                                                </div>
                                                <p className="text-[11px] text-slate-400 mt-0.5">{plat.tagline}</p>
                                            </div>
                                            <span className="bg-slate-800 text-teal-300 border border-slate-700 text-[10px] font-mono font-bold px-2 py-0.5 rounded-lg whitespace-nowrap">
                                                {plat.discount_badge}
                                            </span>
                                        </div>

                                        {/* Features & Delivery */}
                                        <div className="space-y-1.5 text-[11px]">
                                            <div className="text-slate-300 flex items-center gap-1.5 font-medium">
                                                <span className="text-teal-400 font-bold">⚡</span>
                                                <span>{plat.delivery_estimate}</span>
                                            </div>
                                            <div className="flex flex-wrap gap-1 pt-1">
                                                {plat.features.map((feat, fidx) => (
                                                    <span
                                                        key={fidx}
                                                        className="bg-deepslate text-slate-400 border border-slate-700/80 text-[10px] px-2 py-0.5 rounded-md"
                                                    >
                                                        {feat}
                                                    </span>
                                                ))}
                                            </div>
                                        </div>
                                    </div>

                                    {/* Action Buttons for Prescribed Brand vs Generic Substitute */}
                                    <div className="space-y-2 pt-2 border-t border-slate-700/80">
                                        {/* Direct Brand Link */}
                                        <a
                                            href={plat.brand_search_url}
                                            target="_blank"
                                            rel="noopener noreferrer"
                                            className="w-full bg-deepslate hover:bg-slate-800 text-slate-200 border border-slate-700 hover:border-slate-600 font-bold text-xs py-2 px-3 rounded-xl transition-all flex items-center justify-between group"
                                        >
                                            <span className="truncate">Search Brand ({selected.brand_name})</span>
                                            <ArrowUpRight className="w-4 h-4 text-slate-400 group-hover:text-teal-300 transition-colors ml-1" />
                                        </a>

                                        {/* Direct Generic Link if Available */}
                                        {bestGenericAltName && isBranded && (
                                            <a
                                                href={plat.generic_search_url}
                                                target="_blank"
                                                rel="noopener noreferrer"
                                                className="w-full bg-emerald-500/15 hover:bg-emerald-500/25 text-emerald-300 border border-emerald-500/40 hover:border-emerald-500/60 font-bold text-xs py-2 px-3 rounded-xl transition-all flex items-center justify-between group"
                                            >
                                                <span className="truncate">Search Generic ({bestGenericAltName})</span>
                                                <ArrowUpRight className="w-4 h-4 text-emerald-400 group-hover:translate-x-0.5 transition-transform ml-1" />
                                            </a>
                                        )}
                                    </div>
                                </div>
                            ))}
                        </div>
                    </div>

                    {/* Governance & Provider Disclosure Note */}
                    <div className="bg-midnight border border-slate-700/80 p-5 rounded-3xl text-slate-400 text-xs space-y-2">
                        <div className="flex items-center gap-2 text-slate-300 font-bold">
                            <ShieldCheck className="w-4 h-4 text-teal-400" />
                            Data Source Attribution & Operational Governance
                        </div>
                        <p className="text-[11px] leading-relaxed">
                            {data?.disclaimer} All prices are grounded in verified 253k Indian medicine records. Nearby pharmacies are geocoded based on certified Indian pharmaceutical networks (Pradhan Mantri Bhartiya Janaushadhi Pariyojana, Apollo, MedPlus, Wellness Forever). External e-pharmacy platforms open via direct search deep-links with zero data leakage. Automated order placement is disabled.
                        </p>
                    </div>
                </div>
            ) : (
                <div className="bg-deepslate/60 border border-slate-700/80 rounded-3xl p-12 text-center text-slate-400 text-sm">
                    No medicine catalog records found for "{medicine}". Please try another drug name.
                </div>
            )}
        </div >
    );
};
