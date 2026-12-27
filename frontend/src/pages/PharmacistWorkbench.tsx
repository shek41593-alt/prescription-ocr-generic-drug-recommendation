import React, { useEffect, useState } from 'react';
import {
    Stethoscope,
    CheckCircle2,
    AlertTriangle,
    FileText,
    Send,
    UserCheck,
    RefreshCw,
    ShieldCheck
} from 'lucide-react';
import { listPrescriptions, submitHumanReview, getPrescriptionImageUrl } from '../services/api';
import { PrescriptionRecord } from '../types';
import { PipelineStepper } from '../components/PipelineStepper';

export const PharmacistWorkbench: React.FC = () => {
    const [prescriptions, setPrescriptions] = useState<PrescriptionRecord[]>([]);
    const [loading, setLoading] = useState(true);
    const [selectedScan, setSelectedScan] = useState<PrescriptionRecord | null>(null);

    const [reviewerId, setReviewerId] = useState('PHARMACIST_001');
    const [action, setAction] = useState<'ACCEPT' | 'CORRECT' | 'REJECT' | 'MARK_UNREADABLE'>('CORRECT');
    const [correctedName, setCorrectedName] = useState('');
    const [correctedStrength, setCorrectedStrength] = useState('');
    const [correctedForm, setCorrectedForm] = useState('');
    const [notes, setNotes] = useState('');

    const [submitting, setSubmitting] = useState(false);
    const [feedback, setFeedback] = useState<{ type: 'success' | 'error'; message: string } | null>(null);

    const fetchQueue = () => {
        setLoading(true);
        listPrescriptions()
            .then((data) => {
                setPrescriptions(data.prescriptions || []);
                setLoading(false);
                if (data.prescriptions && data.prescriptions.length > 0 && !selectedScan) {
                    setSelectedScan(data.prescriptions[0]);
                }
            })
            .catch(() => setLoading(false));
    };

    useEffect(() => {
        fetchQueue();
    }, []);

    const handleSubmitReview = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!selectedScan) return;

        setSubmitting(true);
        setFeedback(null);

        try {
            const res = await submitHumanReview(selectedScan.scan_id, {
                reviewer_id: reviewerId,
                action,
                corrected_medicine_name: correctedName || undefined,
                corrected_strength: correctedStrength || undefined,
                corrected_dosage_form: correctedForm || undefined,
                notes: notes || undefined
            });

            setSubmitting(false);
            setFeedback({
                type: 'success',
                message: `Review decision recorded successfully for '${res.scan_id}'. Action: ${action}${res.is_duplicate_submission ? ' (Updated Existing Review)' : ''}`
            });
            fetchQueue();
        } catch (err: any) {
            setSubmitting(false);
            setFeedback({
                type: 'error',
                message: err.message || 'Failed to submit pharmacist review decision.'
            });
        }
    };

    return (
        <div className="space-y-6 max-w-7xl mx-auto">
            <div className="border-b border-slate-700/80 pb-4">
                <div className="flex items-center gap-2.5">
                    <div className="w-9 h-9 rounded-xl bg-gold-400/15 border border-gold-400/30 flex items-center justify-center">
                        <Stethoscope className="w-5 h-5 text-gold-400" />
                    </div>
                    <div>
                        <div className="flex items-center gap-2">
                            <h2 className="text-xl font-black text-slate-100">Pharmacist Review Workbench</h2>
                            <span className="bg-amber-400/10 text-amber-300 border border-amber-400/30 text-[10px] font-mono font-bold px-2.5 py-0.5 rounded-full">
                                Layer 9 Human-in-the-Loop Gate
                            </span>
                        </div>
                        <p className="text-slate-400 text-xs mt-0.5">
                            Review prescription candidates flagged by safety rules, perform line-by-line medicine corrections, and sign off verified drug orders.
                        </p>
                    </div>
                </div>
            </div>

            {/* 12-Layer Interactive Stepper */}
            <PipelineStepper currentStep={9} />

            {feedback && (
                <div
                    className={`p-4 rounded-2xl text-xs font-semibold border backdrop-blur-xl flex items-center gap-2 ${feedback.type === 'success'
                        ? 'bg-emerald-950/60 border-emerald-700/60 text-emerald-300'
                        : 'bg-rose-950/60 border-rose-700/60 text-rose-300'
                        }`}
                >
                    {feedback.type === 'success' ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    ) : (
                        <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                    )}
                    <span>{feedback.message}</span>
                </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                {/* Left 1 Col: Prescription Queue */}
                <div className="bg-deepslate/90 p-5 rounded-3xl border border-slate-700/80 shadow-xl backdrop-blur-xl space-y-4">
                    <h3 className="font-bold text-slate-100 text-sm border-b border-slate-700/80 pb-3 flex justify-between items-center">
                        <span className="flex items-center gap-2">
                            <FileText className="w-4 h-4 text-teal-400" />
                            <span>Review Queue</span>
                        </span>
                        <div className="flex items-center gap-2">
                            <span className="text-xs font-mono text-teal-300 bg-midnight px-2 py-0.5 rounded border border-slate-700">
                                {prescriptions.length} Session(s)
                            </span>
                            <button
                                onClick={fetchQueue}
                                title="Refresh Queue"
                                className="p-1 hover:bg-slate-700/50 rounded-lg text-slate-400 hover:text-slate-200 transition-colors"
                            >
                                <RefreshCw className="w-3.5 h-3.5" />
                            </button>
                        </div>
                    </h3>

                    {loading ? (
                        <div className="flex flex-col items-center justify-center py-10 text-slate-400 space-y-2">
                            <div className="animate-spin rounded-full h-6 w-6 border-2 border-teal-500 border-t-transparent" />
                            <span className="text-xs">Loading queue...</span>
                        </div>
                    ) : (
                        <div className="space-y-2.5 max-h-[600px] overflow-y-auto pr-1">
                            {prescriptions.length === 0 ? (
                                <p className="text-xs text-slate-400 py-8 text-center italic">No prescriptions currently in review queue.</p>
                            ) : (
                                prescriptions.map((p) => (
                                    <div
                                        key={p.scan_id}
                                        onClick={() => {
                                            setSelectedScan(p);
                                            setCorrectedName(p.needs_verification?.[0]?.medicine_name || '');
                                        }}
                                        className={`p-3.5 rounded-2xl cursor-pointer transition-all border text-xs space-y-1.5 ${selectedScan?.scan_id === p.scan_id
                                            ? 'bg-teal-500/15 border-teal-500/60 shadow-lg shadow-teal-950/50'
                                            : 'bg-midnight/70 hover:bg-slate-800/80 border-slate-800'
                                            }`}
                                    >
                                        <div className="flex justify-between items-center font-bold">
                                            <span className="text-slate-200 font-mono">{p.scan_id}</span>
                                            <span
                                                className={`px-2.5 py-0.5 rounded-full text-[10px] font-mono ${p.status === 'NEEDS_HUMAN_REVIEW'
                                                    ? 'bg-amber-400/10 text-amber-300 border border-amber-400/30'
                                                    : 'bg-emerald-400/10 text-emerald-300 border border-emerald-400/30'
                                                    }`}
                                            >
                                                {p.status}
                                            </span>
                                        </div>
                                        <p className="text-slate-400 text-[11px] truncate">
                                            {p.needs_verification?.[0]?.decision_reason || 'Extracted candidate for verification'}
                                        </p>
                                    </div>
                                ))
                            )}
                        </div>
                    )}
                </div>

                {/* Right 2 Cols: Review Detail & Structured Action Form */}
                {selectedScan ? (
                    <div className="lg:col-span-2 space-y-6">
                        <div className="bg-deepslate/90 p-6 rounded-3xl border border-slate-700/80 shadow-xl backdrop-blur-xl space-y-4">
                            <div className="flex justify-between items-center border-b border-slate-700/80 pb-3">
                                <h3 className="font-extrabold text-slate-100 text-sm font-mono flex items-center gap-2">
                                    <ShieldCheck className="w-4 h-4 text-teal-400" />
                                    <span>Scan Evidence: {selectedScan.scan_id}</span>
                                </h3>
                                <span className="text-xs text-slate-400 font-mono">{selectedScan.timestamp}</span>
                            </div>

                            {/* Split Image & OCR Evidence */}
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                <div className="bg-midnight/90 p-3 rounded-2xl border border-slate-800 flex items-center justify-center min-h-[240px]">
                                    <img
                                        src={getPrescriptionImageUrl(selectedScan.scan_id)}
                                        alt="Scan"
                                        className="max-h-[240px] object-contain rounded-xl shadow-lg"
                                        onError={(e) => {
                                            (e.target as HTMLElement).style.display = 'none';
                                        }}
                                    />
                                </div>
                                <div className="bg-midnight/70 p-4 rounded-2xl border border-slate-800 text-xs space-y-2.5">
                                    <span className="font-bold text-teal-400 block uppercase text-[10px] tracking-wider">
                                        Extracted OCR Line Candidates:
                                    </span>
                                    {(selectedScan.medicines || selectedScan.needs_verification || []).map((m, mIdx) => (
                                        <div key={mIdx} className="bg-deepslate p-2.5 rounded-xl border border-slate-700/80">
                                            <span className="font-bold text-slate-200 block font-mono">{m.medicine_name_as_written || m.medicine_name}</span>
                                            <span className="text-[10px] text-slate-400 block mt-0.5">
                                                Confidence: {((m.confidence_score || 0.92) * 100).toFixed(0)}% • Form: {m.dosage_form}
                                            </span>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        </div>

                        {/* Review Action Form */}
                        <form onSubmit={handleSubmitReview} className="bg-deepslate/90 p-6 rounded-3xl border border-slate-700/80 shadow-xl backdrop-blur-xl space-y-4 text-xs">
                            <h3 className="font-extrabold text-slate-100 text-sm border-b border-slate-700/80 pb-3 flex items-center gap-2">
                                <UserCheck className="w-4 h-4 text-gold-400" />
                                <span>Sign Off Pharmacist Verification Decision</span>
                            </h3>

                            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                <div>
                                    <label className="font-bold text-slate-300 block mb-1">Pharmacist Reviewer ID:</label>
                                    <input
                                        type="text"
                                        value={reviewerId}
                                        onChange={(e) => setReviewerId(e.target.value)}
                                        className="w-full bg-midnight border border-slate-700 rounded-xl p-2.5 text-slate-100 font-mono focus:outline-none focus:border-teal-500"
                                        required
                                    />
                                </div>
                                <div>
                                    <label className="font-bold text-slate-300 block mb-1">Review Action Decision:</label>
                                    <select
                                        value={action}
                                        onChange={(e) => setAction(e.target.value as any)}
                                        className="w-full bg-midnight border border-slate-700 rounded-xl p-2.5 font-bold text-teal-300 focus:outline-none focus:border-teal-500"
                                    >
                                        <option value="ACCEPT">ACCEPT (Approve Extracted Candidates)</option>
                                        <option value="CORRECT">CORRECT (Override Brand / Strength)</option>
                                        <option value="REJECT">REJECT (Invalid Prescription)</option>
                                        <option value="MARK_UNREADABLE">MARK_UNREADABLE (Illegible Handwriting)</option>
                                    </select>
                                </div>
                            </div>

                            {action === 'CORRECT' && (
                                <div className="bg-midnight/80 p-4 rounded-2xl border border-teal-500/30 space-y-3">
                                    <span className="font-bold text-teal-400 block text-[11px] uppercase tracking-wider">
                                        Pharmacist Correction Inputs:
                                    </span>
                                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                                        <div>
                                            <label className="text-slate-400 block text-[10px] mb-1">Corrected Brand/Generic Name:</label>
                                            <input
                                                type="text"
                                                value={correctedName}
                                                onChange={(e) => setCorrectedName(e.target.value)}
                                                placeholder="e.g. Augmentin 625mg"
                                                className="w-full bg-deepslate border border-slate-700 rounded-xl p-2 text-slate-100 text-xs focus:border-teal-500"
                                            />
                                        </div>
                                        <div>
                                            <label className="text-slate-400 block text-[10px] mb-1">Corrected Strength:</label>
                                            <input
                                                type="text"
                                                value={correctedStrength}
                                                onChange={(e) => setCorrectedStrength(e.target.value)}
                                                placeholder="e.g. 625mg"
                                                className="w-full bg-deepslate border border-slate-700 rounded-xl p-2 text-slate-100 text-xs focus:border-teal-500"
                                            />
                                        </div>
                                        <div>
                                            <label className="text-slate-400 block text-[10px] mb-1">Corrected Dosage Form:</label>
                                            <input
                                                type="text"
                                                value={correctedForm}
                                                onChange={(e) => setCorrectedForm(e.target.value)}
                                                placeholder="e.g. Tablet"
                                                className="w-full bg-deepslate border border-slate-700 rounded-xl p-2 text-slate-100 text-xs focus:border-teal-500"
                                            />
                                        </div>
                                    </div>
                                </div>
                            )}

                            <div>
                                <label className="font-bold text-slate-300 block mb-1">Clinical Audit Justification Notes:</label>
                                <textarea
                                    value={notes}
                                    onChange={(e) => setNotes(e.target.value)}
                                    rows={2}
                                    placeholder="Enter clinical reason or justification notes..."
                                    className="w-full bg-midnight border border-slate-700 rounded-xl p-2.5 text-slate-100 focus:outline-none focus:border-teal-500 text-xs"
                                />
                            </div>

                            <button
                                type="submit"
                                disabled={submitting}
                                className="w-full bg-teal-500 hover:bg-teal-400 text-white font-bold py-3 rounded-xl transition-all shadow-md shadow-teal-500/20 text-xs disabled:opacity-50 flex items-center justify-center gap-2"
                            >
                                <Send className="w-4 h-4" />
                                <span>{submitting ? 'Recording Audit Decision...' : 'Submit Signed Pharmacist Verification'}</span>
                            </button>
                        </form>
                    </div>
                ) : (
                    <div className="lg:col-span-2 bg-deepslate/90 p-12 rounded-3xl border border-slate-700/80 text-center text-slate-400 text-xs">
                        Select a prescription scan session from the queue to begin pharmacist review.
                    </div>
                )}
            </div>
        </div>
    );
};

