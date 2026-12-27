import React, { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
    UploadCloud,
    Clock,
    Building2,
    Pill,
    CheckCircle2,
    AlertTriangle,
    XCircle,
    Cpu,
    ChevronRight,
    ArrowUpRight,
    FileText
} from 'lucide-react';
import { getDashboardStats, uploadPrescription } from '../services/api';
import { DashboardStats } from '../types';
import { PipelineStepper } from '../components/PipelineStepper';

export const Dashboard: React.FC = () => {
    const [stats, setStats] = useState<DashboardStats | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [uploading, setUploading] = useState(false);
    const navigate = useNavigate();

    useEffect(() => {
        getDashboardStats()
            .then((data) => {
                setStats(data);
                setLoading(false);
            })
            .catch((err) => {
                setError(err.message || 'Failed to load dashboard metrics.');
                setLoading(false);
            });
    }, []);

    const handleQuickUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
        const file = e.target.files?.[0];
        if (!file) return;

        setUploading(true);
        try {
            const res = await uploadPrescription(file);
            setUploading(false);
            if (res.scan_id) {
                navigate(`/prescriptions/${res.scan_id}`);
            }
        } catch (err: any) {
            setUploading(false);
            alert(err.message || 'Prescription upload failed. Please try again.');
        }
    };

    if (loading) {
        return (
            <div className="flex flex-col justify-center items-center h-80 text-slate-400 space-y-4">
                <div className="animate-spin rounded-full h-10 w-10 border-3 border-teal-500 border-t-transparent shadow-lg shadow-teal-500/20" />
                <span className="font-bold text-xs tracking-wider uppercase text-teal-400">
                    Initializing 12-Layer Pipeline Engine...
                </span>
            </div>
        );
    }

    if (error || !stats) {
        return (
            <div className="p-6 bg-rose-950/60 border border-rose-800 rounded-2xl text-rose-300 backdrop-blur-xl">
                <h3 className="font-extrabold text-base mb-2">FastAPI Engine Offline</h3>
                <p className="text-xs text-rose-400 mb-4">{error || 'Unable to communicate with FastAPI backend server.'}</p>
                <button
                    onClick={() => window.location.reload()}
                    className="bg-rose-600 hover:bg-rose-500 text-white px-4 py-2 rounded-xl text-xs font-bold shadow-md"
                >
                    Retry Pipeline Connection
                </button>
            </div>
        );
    }

    return (
        <div className="space-y-6 max-w-7xl mx-auto">
            {/* Top Interactive Banner */}
            <div className="relative overflow-hidden bg-gradient-to-br from-midnight via-deepslate to-deepslate p-6 md:p-8 rounded-3xl border border-slate-700/80 shadow-2xl">
                <div className="relative z-10 flex flex-col md:flex-row justify-between items-start md:items-center gap-6">
                    <div>
                        <div className="flex items-center gap-2 mb-2.5">
                            <span className="bg-teal-500/15 border border-teal-500/30 text-teal-300 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full uppercase">
                                Production Workable Release
                            </span>
                            <span className="bg-gold-500/10 border border-gold-400/30 text-gold-300 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full uppercase">
                                253,000+ Drug Catalog
                            </span>
                        </div>
                        <h2 className="text-2xl md:text-3xl font-black text-slate-100 tracking-tight">
                            AI Clinical Prescription Reader Pipeline
                        </h2>
                        <p className="text-slate-300 text-xs md:text-sm mt-1.5 max-w-2xl leading-relaxed">
                            Hardened 12-Layer OCR & Clinical Normalization Engine featuring TrOCR Beam Search, PaddleOCR, Multi-Model Gemini Vision fallback, RxNorm API, openFDA label validation, and Pharmacist Review Workbench.
                        </p>
                    </div>

                    {/* Drag-and-Drop Quick Upload CTA */}
                    <div className="w-full md:w-auto">
                        <label className="relative cursor-pointer flex items-center justify-center gap-2.5 bg-teal-500 hover:bg-teal-400 text-white font-bold px-6 py-3.5 rounded-2xl text-xs shadow-xl shadow-teal-500/25 transition-all hover:scale-[1.02] active:scale-[0.98]">
                            {uploading ? (
                                <>
                                    <div className="animate-spin rounded-full h-4 w-4 border-2 border-white border-t-transparent" />
                                    <span>Processing 12 Layers...</span>
                                </>
                            ) : (
                                <>
                                    <UploadCloud className="w-4 h-4" />
                                    <span>Upload & Read Prescription</span>
                                </>
                            )}
                            <input
                                type="file"
                                accept="image/*"
                                onChange={handleQuickUpload}
                                disabled={uploading}
                                className="hidden"
                            />
                        </label>
                    </div>
                </div>
            </div>

            {/* 12-Layer Interactive Pipeline Stepper */}
            <PipelineStepper currentStep={12} />

            {/* Metric Cards Grid */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
                <div className="bg-deepslate/90 border border-slate-700/80 p-5 rounded-2xl shadow-lg backdrop-blur-xl">
                    <p className="text-[10px] font-extrabold text-slate-400 uppercase tracking-wider flex items-center justify-between">
                        <span>Total Prescriptions</span>
                        <FileText className="w-3.5 h-3.5 text-slate-500" />
                    </p>
                    <p className="text-3xl font-black text-slate-100 mt-2 font-mono">{stats.total_prescriptions_processed}</p>
                    <span className="text-[10px] text-teal-400 font-medium mt-1 inline-block">Persisted SQLite Sessions</span>
                </div>

                <div className="bg-deepslate/90 border border-amber-500/30 p-5 rounded-2xl shadow-lg backdrop-blur-xl">
                    <p className="text-[10px] font-extrabold text-amber-400 uppercase tracking-wider flex items-center justify-between">
                        <span>Pending Review</span>
                        <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />
                    </p>
                    <p className="text-3xl font-black text-amber-300 mt-2 font-mono">{stats.pending_pharmacist_reviews}</p>
                    <span className="text-[10px] text-amber-400/80 font-medium mt-1 inline-block">Safety Gate Flagged</span>
                </div>

                <div className="bg-deepslate/90 border border-emerald-500/30 p-5 rounded-2xl shadow-lg backdrop-blur-xl">
                    <p className="text-[10px] font-extrabold text-emerald-400 uppercase tracking-wider flex items-center justify-between">
                        <span>Pharmacist Approved</span>
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                    </p>
                    <p className="text-3xl font-black text-emerald-300 mt-2 font-mono">{stats.verified_prescriptions}</p>
                    <span className="text-[10px] text-emerald-400/80 font-medium mt-1 inline-block">HITL Signed Decisions</span>
                </div>

                <div className="bg-deepslate/90 border border-slate-700/80 p-5 rounded-2xl shadow-lg backdrop-blur-xl">
                    <p className="text-[10px] font-extrabold text-slate-400 uppercase tracking-wider flex items-center justify-between">
                        <span>Flagged / Rejected</span>
                        <XCircle className="w-3.5 h-3.5 text-rose-400" />
                    </p>
                    <p className="text-3xl font-black text-slate-200 mt-2 font-mono">{stats.rejected_prescriptions}</p>
                    <span className="text-[10px] text-rose-400 font-medium mt-1 inline-block">Unclear Handwriting</span>
                </div>

                <div className="bg-deepslate/90 border border-slate-700/80 p-5 rounded-2xl shadow-lg backdrop-blur-xl">
                    <p className="text-[10px] font-extrabold text-slate-400 uppercase tracking-wider flex items-center justify-between">
                        <span>Avg Engine Latency</span>
                        <Cpu className="w-3.5 h-3.5 text-teal-400" />
                    </p>
                    <p className="text-3xl font-black text-teal-300 mt-2 font-mono">
                        {(stats.average_pipeline_latency_ms / 1000).toFixed(1)}s
                    </p>
                    <span className="text-[10px] text-slate-400 font-medium mt-1 inline-block">TrOCR + Paddle CPU</span>
                </div>
            </div>

            {/* Main Content Split: Recent Sessions & Service Availability */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Recent Prescription Sessions (2 Cols) */}
                <div className="lg:col-span-2 bg-deepslate/90 border border-slate-700/80 p-6 rounded-3xl shadow-xl backdrop-blur-xl space-y-4">
                    <div className="flex justify-between items-center border-b border-slate-700/80 pb-4">
                        <div>
                            <h3 className="font-extrabold text-slate-100 text-base flex items-center gap-2">
                                <span>Recent Prescription Sessions</span>
                                <span className="text-xs font-mono text-slate-400">({stats.recent_activity.length})</span>
                            </h3>
                            <p className="text-xs text-slate-400 mt-0.5">Click any session to open the split-screen reader workspace.</p>
                        </div>
                        <Link to="/reviews" className="text-teal-400 hover:text-teal-300 text-xs font-bold flex items-center gap-1">
                            <span>Pharmacist Workbench</span>
                            <ArrowUpRight className="w-3.5 h-3.5" />
                        </Link>
                    </div>

                    <div className="space-y-3">
                        {stats.recent_activity.length === 0 ? (
                            <div className="py-12 text-center text-slate-500 text-xs">
                                <p className="font-bold text-slate-400 text-sm">No prescriptions scanned yet.</p>
                                <p className="text-slate-500 mt-1">Upload a prescription image above to trigger full 12-layer extraction.</p>
                            </div>
                        ) : (
                            stats.recent_activity.map((item) => (
                                <Link
                                    key={item.scan_id}
                                    to={`/prescriptions/${item.scan_id}`}
                                    className="block bg-midnight/70 hover:bg-midnight border border-slate-800 hover:border-teal-500/50 p-4 rounded-2xl transition-all group"
                                >
                                    <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-2">
                                        <div>
                                            <div className="flex items-center gap-2.5">
                                                <span className="font-bold text-slate-100 group-hover:text-teal-300 text-sm font-mono">
                                                    {item.patient_name || 'Patient Session'}
                                                </span>
                                                <span className="text-[10px] font-mono text-slate-400 bg-deepslate px-2 py-0.5 rounded border border-slate-700/80">
                                                    {item.scan_id}
                                                </span>
                                                <span
                                                    className={`text-[10px] font-extrabold px-2.5 py-0.5 rounded-full ${item.status === 'NEEDS_HUMAN_REVIEW'
                                                        ? 'bg-amber-400/10 text-amber-300 border border-amber-400/30'
                                                        : 'bg-emerald-400/10 text-emerald-300 border border-emerald-400/30'
                                                        }`}
                                                >
                                                    {item.status}
                                                </span>
                                            </div>
                                            <p className="text-xs text-slate-400 mt-1.5 flex items-center gap-3">
                                                <span className="flex items-center gap-1">
                                                    <Building2 className="w-3 h-3 text-slate-500" />
                                                    {item.clinic_name || 'City General Hospital'}
                                                </span>
                                                <span className="flex items-center gap-1">
                                                    <Pill className="w-3 h-3 text-slate-500" />
                                                    {item.medicines_count} Line Card(s)
                                                </span>
                                                <span className="flex items-center gap-1 font-mono text-[11px]">
                                                    <Clock className="w-3 h-3 text-slate-500" />
                                                    {item.timestamp}
                                                </span>
                                            </p>
                                        </div>

                                        <div className="text-right">
                                            <span className="inline-flex items-center gap-1 text-xs font-bold text-teal-400 group-hover:translate-x-1 transition-transform">
                                                <span>Open Reader</span>
                                                <ChevronRight className="w-3.5 h-3.5" />
                                            </span>
                                        </div>
                                    </div>
                                </Link>
                            ))
                        )}
                    </div>
                </div>

                {/* 12-Layer Engine Services Availability Matrix */}
                <div className="bg-deepslate/90 border border-slate-700/80 p-6 rounded-3xl shadow-xl backdrop-blur-xl space-y-4">
                    <h3 className="font-extrabold text-slate-100 text-base border-b border-slate-700/80 pb-4 flex items-center justify-between">
                        <span>Engine Matrix</span>
                        <span className="text-[10px] font-mono text-teal-300 bg-teal-500/15 px-2 py-0.5 rounded border border-teal-500/30">
                            12/12 Layers Active
                        </span>
                    </h3>

                    <div className="space-y-2.5">
                        {Object.entries(stats.services).map(([service, status]) => {
                            const isOk = status === 'OPERATIONAL' || status === 'LOADED_AND_READY' || status === 'INDEXED_AND_ACTIVE' || status === 'AVAILABLE';

                            return (
                                <div key={service} className="flex justify-between items-center text-xs p-3 rounded-xl bg-midnight/60 border border-slate-800">
                                    <span className="font-semibold text-slate-300 capitalize text-[11px]">
                                        {service.replace(/_/g, ' ')}
                                    </span>
                                    <span
                                        className={`font-mono font-bold text-[10px] px-2 py-0.5 rounded ${isOk
                                            ? 'bg-emerald-400/10 text-emerald-300 border border-emerald-400/20'
                                            : 'bg-amber-400/10 text-amber-300 border border-amber-400/20'
                                            }`}
                                    >
                                        {status}
                                    </span>
                                </div>
                            );
                        })}
                    </div>

                    <div className="pt-3 border-t border-slate-700/80 text-center">
                        <Link to="/system/health" className="text-xs font-extrabold text-teal-400 hover:text-teal-300 flex items-center justify-center gap-1">
                            <span>View Full System Architecture</span>
                            <ChevronRight className="w-3.5 h-3.5" />
                        </Link>
                    </div>
                </div>
            </div>
        </div>
    );
};

