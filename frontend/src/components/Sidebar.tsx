import React, { useState } from 'react';
import { NavLink } from 'react-router-dom';
import {
    LayoutDashboard,
    UploadCloud,
    Stethoscope,
    BookOpen,
    Store,
    ShieldCheck,
    ClipboardList,
    Settings as SettingsIcon,
    ChevronLeft,
    ChevronRight,
    Activity
} from 'lucide-react';

export const Sidebar: React.FC = () => {
    const [collapsed, setCollapsed] = useState(false);

    const navItems = [
        { path: '/dashboard', label: 'Pipeline Dashboard', icon: LayoutDashboard, layer: 'L12' },
        { path: '/prescriptions/new', label: 'Upload & Process', icon: UploadCloud, layer: 'L1-3' },
        { path: '/reviews', label: 'Pharmacist Workbench', icon: Stethoscope, layer: 'L9' },
        { path: '/medical-knowledge', label: 'RxNorm & Knowledge', icon: BookOpen, layer: 'L7-8' },
        { path: '/pharmacies', label: 'Cost & Routing', icon: Store, layer: 'L10-11' },
        { path: '/system/health', label: 'Multi-Engine Status', icon: ShieldCheck, layer: 'L4-5' },
        { path: '/audit', label: 'Audit & Traceability', icon: ClipboardList, layer: 'L9' },
        { path: '/settings', label: 'Pipeline Settings', icon: SettingsIcon, layer: 'Config' }
    ];

    return (
        <aside
            className={`bg-midnight border-r border-slate-800 text-slate-200 transition-all duration-300 flex flex-col min-h-screen z-30 select-none ${collapsed ? 'w-16' : 'w-64'
                }`}
        >
            {/* Header / Brand */}
            <div className="p-4 border-b border-slate-800/80 flex justify-between items-center">
                {!collapsed && (
                    <div className="flex items-center gap-2">
                        <div className="w-6 h-6 rounded-lg bg-teal-500/10 border border-teal-500/30 flex items-center justify-center text-teal-400">
                            <Activity className="w-3.5 h-3.5" />
                        </div>
                        <span className="font-extrabold text-[11px] uppercase tracking-wider text-slate-300">
                            Clinical Pipeline
                        </span>
                    </div>
                )}
                <button
                    onClick={() => setCollapsed(!collapsed)}
                    className="text-slate-400 hover:text-teal-400 p-1.5 rounded-lg hover:bg-deepslate text-xs transition-colors mx-auto"
                    title={collapsed ? 'Expand Sidebar' : 'Collapse Sidebar'}
                >
                    {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
                </button>
            </div>

            {/* Navigation Items */}
            <nav className="flex-1 p-2.5 space-y-1.5 overflow-y-auto">
                {navItems.map((item) => {
                    const IconComponent = item.icon;
                    return (
                        <NavLink
                            key={item.path}
                            to={item.path}
                            className={({ isActive }) =>
                                `flex items-center justify-between px-3 py-2.5 rounded-xl text-xs font-semibold transition-all duration-200 group ${isActive
                                    ? 'bg-gradient-to-r from-teal-500/20 via-teal-500/10 to-transparent text-teal-300 border-l-2 border-l-gold-400 border-y border-r border-teal-500/30 shadow-sm'
                                    : 'text-slate-400 hover:bg-deepslate/60 hover:text-slate-100 border border-transparent'
                                }`
                            }
                        >
                            <div className="flex items-center gap-3">
                                <IconComponent className="w-4 h-4 transition-transform group-hover:scale-110" />
                                {!collapsed && <span>{item.label}</span>}
                            </div>
                            {!collapsed && (
                                <span className="text-[9px] font-mono font-medium px-1.5 py-0.5 rounded bg-deepslate border border-slate-700/80 text-slate-400 group-hover:text-slate-300">
                                    {item.layer}
                                </span>
                            )}
                        </NavLink>
                    );
                })}
            </nav>

            {/* System Status Footer */}
            <div className="p-3.5 border-t border-slate-800 text-xs text-slate-400 bg-midnight/90">
                {!collapsed ? (
                    <div className="space-y-1.5 p-2 rounded-xl bg-deepslate/50 border border-slate-800">
                        <div className="flex items-center justify-between">
                            <span className="font-bold text-slate-200 text-[11px]">Ensemble Active</span>
                            <span className="flex h-2 w-2 relative">
                                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                            </span>
                        </div>
                        <p className="text-[10px] text-slate-400 font-mono truncate">
                            TrOCR • Paddle • Gemini
                        </p>
                    </div>
                ) : (
                    <div className="text-center font-mono font-bold text-teal-400 text-[10px]">12L</div>
                )}
            </div>
        </aside>
    );
};

