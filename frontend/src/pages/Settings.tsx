import React from 'react';
import { Sliders, Cpu, Lock, CheckCircle2 } from 'lucide-react';

export const Settings: React.FC = () => {
    return (
        <div className="space-y-6 max-w-4xl mx-auto">
            <div className="border-b border-slate-800 pb-5">
                <div className="flex items-center gap-2.5">
                    <div className="w-9 h-9 rounded-xl bg-teal-500/10 border border-teal-500/30 flex items-center justify-center text-teal-400">
                        <Sliders className="w-5 h-5" />
                    </div>
                    <div>
                        <h2 className="text-xl font-black text-slate-100">System & Pipeline Configuration Settings</h2>
                        <p className="text-slate-400 text-xs mt-0.5">
                            Safe operational parameters and model service configurations. API secrets remain strictly server-side masked.
                        </p>
                    </div>
                </div>
            </div>

            <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 shadow-2xl p-6 space-y-6 backdrop-blur-xl">
                <div className="flex items-center gap-2 border-b border-slate-700/80 pb-3">
                    <Cpu className="w-4 h-4 text-teal-400" />
                    <h3 className="font-bold text-slate-200 text-sm">Active Clinical Pipeline Controls</h3>
                </div>

                <div className="space-y-3.5 text-xs">
                    <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-3 p-4 bg-midnight/80 rounded-2xl border border-slate-700/80">
                        <div className="space-y-0.5">
                            <span className="font-bold text-slate-200 block text-xs">Automated Approval Safety Threshold</span>
                            <p className="text-slate-400 text-[11px]">Minimum CandidateScorer match confidence for automated approval.</p>
                        </div>
                        <span className="font-mono font-bold text-teal-300 bg-teal-500/10 border border-teal-500/30 px-3 py-1.5 rounded-xl text-right w-max">
                            &gt; 0.85 (85%)
                        </span>
                    </div>

                    <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-3 p-4 bg-midnight/80 rounded-2xl border border-slate-700/80">
                        <div className="space-y-0.5">
                            <span className="font-bold text-slate-200 block text-xs">Gemini Instruction Grounding Verification</span>
                            <p className="text-slate-400 text-[11px]">Enforce strict evidence separation for AI-generated dosages.</p>
                        </div>
                        <span className="inline-flex items-center gap-1.5 font-mono font-bold text-emerald-400 bg-emerald-500/10 border border-emerald-500/30 px-3 py-1.5 rounded-xl w-max">
                            <CheckCircle2 className="w-3.5 h-3.5" /> ENABLED (STRICT)
                        </span>
                    </div>

                    <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-3 p-4 bg-midnight/80 rounded-2xl border border-slate-700/80">
                        <div className="space-y-0.5">
                            <span className="font-bold text-slate-200 block text-xs">Multi-Medicine Line Splitting</span>
                            <p className="text-slate-400 text-[11px]">Split complex lines with multiple brand fragments into independent retrieval steps.</p>
                        </div>
                        <span className="inline-flex items-center gap-1.5 font-mono font-bold text-emerald-400 bg-emerald-500/10 border border-emerald-500/30 px-3 py-1.5 rounded-xl w-max">
                            <CheckCircle2 className="w-3.5 h-3.5" /> ENABLED (STRICT)
                        </span>
                    </div>

                    <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-3 p-4 bg-midnight/80 rounded-2xl border border-slate-700/80">
                        <div className="space-y-0.5">
                            <div className="flex items-center gap-1.5">
                                <Lock className="w-3.5 h-3.5 text-amber-400" />
                                <span className="font-bold text-slate-200 block text-xs">Server Secrets Protection</span>
                            </div>
                            <p className="text-slate-400 text-[11px]">GEMINI_API_KEY environment variable is server-side masked and excluded from client bundles.</p>
                        </div>
                        <span className="font-mono font-bold text-slate-400 bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-xl w-max">
                            •••••••••••••••• (MASKED)
                        </span>
                    </div>
                </div>
            </div>
        </div>
    );
};
