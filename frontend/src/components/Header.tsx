import React from 'react';
import { Link } from 'react-router-dom';
import { UploadCloud, ShieldCheck, UserCheck } from 'lucide-react';

interface HeaderProps {
    backendConnected: boolean | null;
    activeReviewer: string;
}

export const Header: React.FC<HeaderProps> = ({ backendConnected, activeReviewer }) => {
    return (
        <header className="bg-midnight/95 border-b border-slate-800 px-6 py-3 flex justify-between items-center sticky top-0 z-40 backdrop-blur-xl shadow-lg">
            <div className="flex items-center gap-3.5">
                <Link to="/dashboard" className="flex items-center gap-3 group">
                    <div className="w-9 h-9 rounded-xl bg-teal-500 ring-1 ring-gold-400/40 flex items-center justify-center text-white font-black text-lg shadow-md shadow-teal-500/20 group-hover:scale-105 transition-transform">
                        Rx
                    </div>
                    <div>
                        <div className="flex items-center gap-2">
                            <h1 className="text-sm font-black tracking-tight text-slate-100 group-hover:text-teal-300 transition-colors">
                                Clinical Rx Pipeline System
                            </h1>
                            <span className="bg-teal-500/15 border border-teal-500/30 text-teal-300 text-[10px] font-mono font-bold px-2 py-0.5 rounded-full">
                                12-Layer Engine
                            </span>
                        </div>
                        <p className="text-[10px] text-slate-400 font-medium mt-0.5">
                            TrOCR • PaddleOCR • Multi-Model Gemini • 253k KB • RxNorm & openFDA
                        </p>
                    </div>
                </Link>
            </div>

            <div className="flex items-center gap-3.5">
                {/* Active Backend Engine Status */}
                <div className="flex items-center gap-2 bg-deepslate/80 border border-slate-700/80 px-3 py-1.5 rounded-full text-xs font-medium">
                    <span
                        className={`w-2 h-2 rounded-full ${backendConnected === null
                            ? 'bg-amber-400 animate-ping'
                            : backendConnected
                                ? 'bg-emerald-400 shadow-sm shadow-emerald-400/50'
                                : 'bg-rose-500 animate-pulse'
                            }`}
                    />
                    <span className="text-slate-300 font-mono text-[11px] flex items-center gap-1.5">
                        <ShieldCheck className="w-3.5 h-3.5 text-teal-400" />
                        {backendConnected === null
                            ? 'Connecting Engine...'
                            : backendConnected
                                ? 'FastAPI: Active'
                                : 'Backend: Offline'}
                    </span>
                </div>

                {/* Quick New Scan CTA Button */}
                <Link
                    to="/prescriptions/new"
                    className="bg-teal-500 hover:bg-teal-400 text-white font-bold px-3.5 py-1.5 rounded-xl text-xs shadow-md shadow-teal-500/20 flex items-center gap-1.5 transition-all hover:scale-[1.02] active:scale-[0.98]"
                >
                    <UploadCloud className="w-3.5 h-3.5" />
                    <span>Upload Prescription</span>
                </Link>

                {/* Pharmacist Session Profile */}
                <div className="flex items-center gap-2.5 border-l border-slate-800 pl-3.5">
                    <div className="w-7 h-7 rounded-lg bg-deepslate border border-gold-500/30 text-gold-400 flex items-center justify-center text-xs font-black shadow-inner">
                        <UserCheck className="w-3.5 h-3.5 text-teal-300" />
                    </div>
                    <div className="text-xs">
                        <p className="font-bold text-slate-200 text-[11px] leading-tight">{activeReviewer}</p>
                        <p className="text-[10px] text-slate-400 font-medium">Verified Pharmacist</p>
                    </div>
                </div>
            </div>
        </header>
    );
};

