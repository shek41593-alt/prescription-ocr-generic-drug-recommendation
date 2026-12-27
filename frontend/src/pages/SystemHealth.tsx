import React, { useEffect, useState } from 'react';
import { Activity, CheckCircle2, AlertTriangle, XCircle, Database, ShieldCheck, RefreshCw } from 'lucide-react';
import { getSystemHealth } from '../services/api';
import { SystemHealthResponse } from '../types';

export const SystemHealth: React.FC = () => {
    const [health, setHealth] = useState<SystemHealthResponse | null>(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        getSystemHealth()
            .then((data) => {
                setHealth(data);
                setLoading(false);
            })
            .catch(() => setLoading(false));
    }, []);

    if (loading) {
        return (
            <div className="flex justify-center items-center h-64 text-slate-400">
                <RefreshCw className="animate-spin h-6 w-6 text-teal-400 mr-3" />
                <span className="text-sm font-mono">Loading system component readiness matrix...</span>
            </div>
        );
    }

    return (
        <div className="space-y-6 max-w-5xl mx-auto">
            <div className="border-b border-slate-800 pb-5">
                <div className="flex items-center gap-2.5">
                    <div className="w-9 h-9 rounded-xl bg-teal-500/10 border border-teal-500/30 flex items-center justify-center text-teal-400">
                        <Activity className="w-5 h-5" />
                    </div>
                    <div>
                        <h2 className="text-xl font-black text-slate-100">System Readiness & Component Operational Health</h2>
                        <p className="text-slate-400 text-xs mt-0.5">
                            Real-time status of local OCR models, protected checkpoints, Gemini context AI connectivity, and database indices.
                        </p>
                    </div>
                </div>
            </div>

            <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 shadow-2xl overflow-hidden backdrop-blur-xl">
                <div className="p-5 border-b border-slate-700/80 flex justify-between items-center bg-midnight/50">
                    <div className="flex items-center gap-2">
                        <Database className="w-4 h-4 text-teal-400" />
                        <h3 className="font-bold text-slate-100 text-sm">Backend & Subsystem Matrix</h3>
                    </div>
                    <span className="text-xs font-mono font-bold text-teal-300 bg-teal-500/10 border border-teal-500/30 px-3 py-1 rounded-full">
                        Environment: {health?.environment || 'production-ready'}
                    </span>
                </div>

                <div className="divide-y divide-slate-700/60 font-medium">
                    {health?.components &&
                        Object.entries(health.components).map(([compKey, comp]) => {
                            const isOk = comp.status === 'OPERATIONAL' || comp.status === 'LOADED_AND_READY' || comp.status === 'LOADED_AND_ACTIVE';
                            const isUnavail = comp.status.includes('UNAVAILABLE');

                            return (
                                <div key={compKey} className="p-4 flex flex-col md:flex-row justify-between md:items-center gap-2 hover:bg-midnight/50 transition-colors">
                                    <div className="space-y-1">
                                        <div className="flex items-center gap-2">
                                            <span className="font-bold text-sm text-slate-100 capitalize">
                                                {compKey.replace(/_/g, ' ')}
                                            </span>
                                            {comp.protected && (
                                                <span className="inline-flex items-center gap-1 text-[10px] font-mono font-bold text-amber-300 bg-amber-500/10 border border-amber-500/30 px-2 py-0.2 rounded">
                                                    <ShieldCheck className="w-3 h-3 text-amber-400" /> Read-Only
                                                </span>
                                            )}
                                        </div>
                                        {comp.checkpoint && (
                                            <p className="text-xs text-slate-400 font-mono">
                                                Checkpoint: <span className="text-slate-300">{comp.checkpoint}</span>
                                            </p>
                                        )}
                                        {comp.model && (
                                            <p className="text-xs text-teal-300 font-semibold font-mono">Model: {comp.model}</p>
                                        )}
                                        {comp.records_count && (
                                            <p className="text-xs text-slate-400">Records Indexed: <span className="text-slate-200 font-mono font-bold">{comp.records_count.toLocaleString()}</span></p>
                                        )}
                                        {comp.note && <p className="text-xs text-slate-500 italic">{comp.note}</p>}
                                    </div>

                                    <span
                                        className={`font-bold text-xs px-3 py-1.5 rounded-xl font-mono self-start md:self-center inline-flex items-center gap-1.5 border ${isOk
                                            ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'
                                            : isUnavail
                                                ? 'bg-slate-800 text-slate-400 border-slate-700'
                                                : 'bg-amber-500/10 text-amber-400 border-amber-500/30'
                                            }`}
                                    >
                                        {isOk ? <CheckCircle2 className="w-3.5 h-3.5" /> : isUnavail ? <XCircle className="w-3.5 h-3.5" /> : <AlertTriangle className="w-3.5 h-3.5" />}
                                        {comp.status}
                                    </span>
                                </div>
                            );
                        })}
                </div>
            </div>
        </div>
    );
};
