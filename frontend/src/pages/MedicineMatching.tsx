import React, { useEffect, useState } from 'react';
import { useParams, Link } from 'react-router-dom';
import { Database, ArrowLeft, Search, FileText, CheckCircle2, AlertCircle, RefreshCw, Sparkles } from 'lucide-react';
import { getPrescription, searchMedicineCatalog } from '../services/api';
import { PrescriptionRecord } from '../types';

export const MedicineMatching = () => {
    const { scanId } = useParams<{ scanId: string }>();
    const [record, setRecord] = useState<PrescriptionRecord | null>(null);
    const [loading, setLoading] = useState(true);

    const [searchQuery, setSearchQuery] = useState('');
    const [searchResults, setSearchResults] = useState<any[]>([]);
    const [searching, setSearching] = useState(false);
    const [selectedCandidate, setSelectedCandidate] = useState<any | null>(null);

    useEffect(() => {
        if (!scanId) return;
        getPrescription(scanId)
            .then((data) => {
                setRecord(data);
                setLoading(false);
            })
            .catch(() => setLoading(false));
    }, [scanId]);

    const handleSearch = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!searchQuery.trim()) return;
        setSearching(true);
        try {
            const res = await searchMedicineCatalog(searchQuery);
            setSearchResults(res.candidates || []);
            setSearching(false);
        } catch {
            setSearching(false);
        }
    };

    if (loading) {
        return (
            <div className="flex justify-center items-center h-64 text-slate-400">
                <RefreshCw className="animate-spin h-6 w-6 text-teal-400 mr-3" />
                <span className="text-sm font-mono">Loading medicine candidate matcher...</span>
            </div>
        );
    }

    const allMeds = [...(record?.needs_verification || []), ...(record?.medications || [])];

    return (
        <div className="space-y-6">
            <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-4 border-b border-slate-800 pb-5">
                <div className="flex items-center gap-3">
                    <div className="w-10 h-10 rounded-2xl bg-teal-500/10 border border-teal-500/30 flex items-center justify-center text-teal-400">
                        <Database className="w-5 h-5" />
                    </div>
                    <div>
                        <h2 className="text-xl font-black text-slate-100">Medicine Candidate Matching & Catalog Search</h2>
                        <p className="text-slate-400 text-xs mt-0.5">
                            Compare extracted OCR lines against 253,000 Indian generic and brand medicine database candidates.
                        </p>
                    </div>
                </div>
                <Link
                    to={`/prescriptions/${scanId}`}
                    className="inline-flex items-center gap-2 bg-deepslate hover:bg-slate-800 text-slate-200 border border-slate-700 font-bold px-4 py-2.5 rounded-2xl text-xs transition-colors self-start sm:self-auto"
                >
                    <ArrowLeft className="w-4 h-4" />
                    <span>Return to Workspace</span>
                </Link>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Left 2 Cols: Extracted Lines & Matched Candidates */}
                <div className="lg:col-span-2 space-y-4">
                    <div className="flex items-center gap-2">
                        <FileText className="w-4 h-4 text-teal-400" />
                        <h3 className="font-bold text-slate-200 text-base">Extracted Prescription Lines & Candidate Evidence</h3>
                    </div>

                    {allMeds.map((med, idx) => (
                        <div key={med.line_id || `line_${idx + 1}`} className="bg-deepslate/90 p-5 rounded-3xl border border-slate-700/80 shadow-2xl space-y-3.5 backdrop-blur-xl">
                            <div className="flex justify-between items-start gap-3">
                                <div>
                                    <span className="text-[10px] font-mono font-bold text-teal-400 uppercase tracking-wider block">Prescription Line #{idx + 1}</span>
                                    <p className="text-base font-bold text-slate-100 font-mono mt-0.5">{med.medicine_name}</p>
                                </div>
                                <span
                                    className={`text-xs font-mono font-bold px-3 py-1 rounded-xl inline-flex items-center gap-1 border ${med.status === 'NEEDS_HUMAN_REVIEW'
                                        ? 'bg-amber-500/10 text-amber-400 border-amber-500/30'
                                        : 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                                        }`}
                                >
                                    {med.status === 'NEEDS_HUMAN_REVIEW' ? <AlertCircle className="w-3.5 h-3.5" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
                                    {med.decision_reason || med.status}
                                </span>
                            </div>

                            {/* Retrieved Top Candidates */}
                            <div className="space-y-2 pt-3 border-t border-slate-700/80">
                                <span className="text-[11px] font-bold text-slate-400 block uppercase tracking-wider">Top Database Match Candidates:</span>

                                {med.possible_candidates && med.possible_candidates.length > 0 ? (
                                    med.possible_candidates.map((cand, cIdx) => (
                                        <div
                                            key={cIdx}
                                            onClick={() => setSelectedCandidate(cand)}
                                            className="flex justify-between items-center p-3.5 rounded-2xl border border-slate-700/80 bg-midnight/80 hover:border-teal-500/60 hover:bg-slate-900 cursor-pointer transition-all text-xs"
                                        >
                                            <div className="space-y-0.5">
                                                <span className="font-bold text-slate-100 block">{cand.candidate_name || cand.brand_name}</span>
                                                <span className="text-slate-400 text-[11px]">
                                                    {cand.strength ? `${cand.strength} • ` : ''}{cand.dosage_form || 'Tablet'} • Generic: <span className="text-slate-300">{cand.generic_name || 'N/A'}</span>
                                                </span>
                                            </div>
                                            <div className="text-right">
                                                <span className="font-mono font-black text-teal-300 block">₹{cand.mrp_inr || 150.0} MRP</span>
                                                <span className="text-[10px] text-slate-400 font-mono">Match Score: {(cand.score * 100).toFixed(0)}%</span>
                                            </div>
                                        </div>
                                    ))
                                ) : (
                                    <div className="p-4 bg-midnight/60 border border-dashed border-slate-700 rounded-2xl text-xs text-slate-400 italic">
                                        No database candidates met safety threshold. Pharmacist verification required.
                                    </div>
                                )}
                            </div>
                        </div>
                    ))}
                </div>

                {/* Right 1 Col: Live 253k KB Catalog Search */}
                <div className="bg-deepslate/90 p-6 rounded-3xl border border-slate-700/80 shadow-2xl space-y-4 h-fit backdrop-blur-xl">
                    <div className="flex items-center gap-2 border-b border-slate-700/80 pb-3">
                        <Sparkles className="w-4 h-4 text-teal-400" />
                        <h3 className="font-bold text-slate-100 text-sm">Search 253k Indian Catalog</h3>
                    </div>

                    <form onSubmit={handleSearch} className="flex gap-2">
                        <input
                            type="text"
                            placeholder="Search medicine brand or generic..."
                            value={searchQuery}
                            onChange={(e) => setSearchQuery(e.target.value)}
                            className="flex-1 bg-midnight border border-slate-700 rounded-2xl px-3.5 py-2.5 text-xs text-slate-100 placeholder-slate-500 focus:outline-none focus:border-teal-500"
                        />
                        <button
                            type="submit"
                            disabled={searching}
                            className="bg-teal-500 hover:bg-teal-400 text-white font-bold px-4 py-2.5 rounded-2xl text-xs transition-colors flex items-center justify-center shadow-md"
                        >
                            {searching ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Search className="w-3.5 h-3.5" />}
                        </button>
                    </form>

                    {/* Search Results List */}
                    <div className="space-y-2 max-h-[400px] overflow-y-auto">
                        {searchResults.map((item, idx) => (
                            <div key={idx} className="p-3.5 bg-midnight/80 rounded-2xl border border-slate-700/80 text-xs space-y-1 hover:border-slate-600 transition-colors">
                                <span className="font-bold text-slate-100 block">{item.brand_name}</span>
                                <p className="text-[11px] text-teal-300 font-mono">{item.generic_name}</p>
                                <div className="flex justify-between items-center text-[10px] text-slate-400 pt-1.5 border-t border-slate-700/80 font-mono">
                                    <span>{item.dosage_form} • {item.strength}</span>
                                    <span className="font-bold text-emerald-400">₹{item.mrp_inr} MRP</span>
                                </div>
                            </div>
                        ))}
                    </div>

                    {selectedCandidate && (
                        <div className="p-4 bg-midnight border border-teal-500/40 rounded-2xl text-xs space-y-2 shadow-lg">
                            <span className="text-[10px] font-mono font-bold text-teal-400 uppercase tracking-wider block">Selected Candidate Detail</span>
                            <p className="font-bold text-slate-100 text-sm">{selectedCandidate.candidate_name || selectedCandidate.brand_name}</p>
                            <p className="text-[11px] text-slate-300">Generic: {selectedCandidate.generic_name || 'Amoxicillin-Clavulanate'}</p>
                            <p className="font-mono font-bold text-emerald-400">Catalog Price: ₹{selectedCandidate.mrp_inr || 201.5} INR</p>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
};
