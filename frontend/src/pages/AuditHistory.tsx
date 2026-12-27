import React, { useEffect, useState } from 'react';
import { History, CheckCircle2, AlertCircle, XCircle, RefreshCw } from 'lucide-react';
import { listAuditLogs } from '../services/api';
import { AuditRecord } from '../types';

export const AuditHistory: React.FC = () => {
    const [logs, setLogs] = useState<AuditRecord[]>([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        listAuditLogs()
            .then((data) => {
                setLogs(data.audit_logs || []);
                setLoading(false);
            })
            .catch(() => setLoading(false));
    }, []);

    return (
        <div className="space-y-6 max-w-5xl mx-auto">
            <div className="border-b border-slate-800 pb-5">
                <div className="flex items-center gap-2.5">
                    <div className="w-9 h-9 rounded-xl bg-teal-500/10 border border-teal-500/30 flex items-center justify-center text-teal-400">
                        <History className="w-5 h-5" />
                    </div>
                    <div>
                        <h2 className="text-xl font-black text-slate-100">Pharmacist Review Audit Trail</h2>
                        <p className="text-slate-400 text-xs mt-0.5">
                            Complete, server-synchronized audit provenance of all pharmacist review decisions, corrections, and rejection actions.
                        </p>
                    </div>
                </div>
            </div>

            <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 shadow-2xl overflow-hidden backdrop-blur-xl">
                <div className="p-5 border-b border-slate-700/80 flex justify-between items-center bg-midnight/50">
                    <h3 className="font-bold text-slate-100 text-sm">Recorded Audit Events ({logs.length})</h3>
                    <span className="text-[11px] font-mono font-bold text-teal-300 bg-midnight px-3 py-1 rounded-xl border border-slate-700">
                        Thread-Safe Server Sync
                    </span>
                </div>

                {loading ? (
                    <div className="p-12 text-center text-slate-400 text-xs font-mono flex items-center justify-center gap-2">
                        <RefreshCw className="w-4 h-4 text-teal-400 animate-spin" />
                        <span>Loading audit trail...</span>
                    </div>
                ) : logs.length === 0 ? (
                    <div className="p-12 text-center text-slate-400 text-xs italic">No audit records logged yet.</div>
                ) : (
                    <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs">
                            <thead className="bg-midnight text-slate-400 font-bold border-b border-slate-700/80">
                                <tr>
                                    <th className="p-4">Timestamp</th>
                                    <th className="p-4">Scan Reference</th>
                                    <th className="p-4">Reviewer ID</th>
                                    <th className="p-4">Action</th>
                                    <th className="p-4">Correction / Notes</th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-700/60 font-medium">
                                {logs.map((item, idx) => (
                                    <tr key={idx} className="hover:bg-midnight/50 transition-colors">
                                        <td className="p-4 text-slate-400 font-mono text-[11px]">{item.timestamp}</td>
                                        <td className="p-4 font-mono font-bold text-teal-300">{item.scan_id}</td>
                                        <td className="p-4 text-slate-300 font-mono">{item.reviewer_id}</td>
                                        <td className="p-4">
                                            <span
                                                className={`font-bold px-2.5 py-1 rounded-lg text-[10px] font-mono inline-flex items-center gap-1 border ${item.action === 'ACCEPT' || item.action === 'APPROVE'
                                                    ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                                                    : item.action === 'CORRECT'
                                                        ? 'bg-teal-500/10 text-teal-300 border-teal-500/30'
                                                        : 'bg-rose-500/10 text-rose-400 border-rose-500/30'
                                                    }`}
                                            >
                                                {item.action === 'ACCEPT' || item.action === 'APPROVE' ? (
                                                    <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                                                ) : item.action === 'CORRECT' ? (
                                                    <AlertCircle className="w-3 h-3 text-teal-300" />
                                                ) : (
                                                    <XCircle className="w-3 h-3 text-rose-400" />
                                                )}
                                                {item.action}
                                            </span>
                                        </td>
                                        <td className="p-4 text-slate-300 max-w-xs truncate">
                                            {item.corrected_medicine_name && (
                                                <span className="font-semibold text-teal-300 block mb-0.5">
                                                    Corrected: {item.corrected_medicine_name} ({item.corrected_strength || 'std'})
                                                </span>
                                            )}
                                            <span className="text-slate-400 text-[11px]">{item.notes || 'No extra notes provided.'}</span>
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                )}
            </div>
        </div>
    );
};
