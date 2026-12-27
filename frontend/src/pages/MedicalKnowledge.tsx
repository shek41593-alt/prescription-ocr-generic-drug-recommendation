import React, { useState, useEffect } from 'react';
import { BookOpen, Search, Globe, CheckCircle2, AlertTriangle, RefreshCw } from 'lucide-react';
import { AbbreviationRecord, DrugTerminologyRecord, ClinicalConceptRecord } from '../types';

export const MedicalKnowledge: React.FC = () => {
    const [activeSection, setActiveSection] = useState<'abbrevs' | 'drugs' | 'concepts' | 'external'>('abbrevs');
    const [searchQuery, setSearchQuery] = useState('');

    const [abbrevs, setAbbrevs] = useState<AbbreviationRecord[]>([]);
    const [drugs, setDrugs] = useState<DrugTerminologyRecord[]>([]);
    const [concepts, setConcepts] = useState<ClinicalConceptRecord[]>([]);
    const [loading, setLoading] = useState(false);

    // External lookup tester state
    const [extTerm, setExtTerm] = useState('Augmentin');
    const [rxnormRes, setRxnormRes] = useState<any>(null);
    const [openfdaRes, setOpenfdaRes] = useState<any>(null);
    const [extLoading, setExtLoading] = useState(false);

    useEffect(() => {
        fetchKnowledge();
    }, [activeSection, searchQuery]);

    const fetchKnowledge = async () => {
        setLoading(true);
        try {
            if (activeSection === 'abbrevs') {
                const res = await fetch(`/api/v1/medical-knowledge/abbreviations/search?q=${encodeURIComponent(searchQuery)}`);
                if (res.ok) {
                    const data = await res.json();
                    setAbbrevs(data);
                }
            } else if (activeSection === 'drugs') {
                const res = await fetch(`/api/v1/medical-knowledge/drugs/search?q=${encodeURIComponent(searchQuery)}`);
                if (res.ok) {
                    const data = await res.json();
                    setDrugs(data);
                }
            } else if (activeSection === 'concepts') {
                const res = await fetch(`/api/v1/medical-knowledge/concepts/search?q=${encodeURIComponent(searchQuery)}`);
                if (res.ok) {
                    const data = await res.json();
                    setConcepts(data);
                }
            }
        } catch (err) {
            console.error('Error fetching medical knowledge:', err);
        } finally {
            setLoading(false);
        }
    };

    const handleExternalTest = async () => {
        if (!extTerm.trim()) return;
        setExtLoading(true);
        try {
            const rxRes = await fetch(`/api/v1/medical-knowledge/rxnorm/lookup?term=${encodeURIComponent(extTerm)}`);
            const rxData = await rxRes.json();
            setRxnormRes(rxData);

            const fdaRes = await fetch(`/api/v1/medical-knowledge/openfda/lookup?brand_name=${encodeURIComponent(extTerm)}`);
            const fdaData = await fdaRes.json();
            setOpenfdaRes(fdaData);
        } catch (err) {
            console.error('External API lookup error:', err);
        } finally {
            setExtLoading(false);
        }
    };

    return (
        <div className="space-y-6">
            <div className="flex justify-between items-center bg-deepslate/90 p-6 rounded-3xl border border-slate-700/80 shadow-2xl backdrop-blur-xl">
                <div className="flex items-center gap-3">
                    <div className="w-10 h-10 rounded-2xl bg-teal-500/10 border border-teal-500/30 flex items-center justify-center text-teal-400">
                        <BookOpen className="w-5 h-5" />
                    </div>
                    <div>
                        <h1 className="text-xl font-black text-slate-100">
                            Medical Knowledge & Terminology Repository
                        </h1>
                        <p className="text-xs text-slate-400 mt-0.5">
                            Curated medical abbreviations, ingredient mappings, clinical concepts, and external RxNorm / openFDA API adapters.
                        </p>
                    </div>
                </div>
            </div>

            {/* Navigation Tabs */}
            <div className="flex border-b border-slate-800 gap-2 overflow-x-auto pb-1">
                {[
                    { id: 'abbrevs', label: 'Medical Abbreviations' },
                    { id: 'drugs', label: 'Drug Terminology & Aliases' },
                    { id: 'concepts', label: 'Clinical Concepts' },
                    { id: 'external', label: 'RxNorm & openFDA Service Test' }
                ].map((sec) => (
                    <button
                        key={sec.id}
                        onClick={() => setActiveSection(sec.id as any)}
                        className={`pb-3 px-4 text-xs font-bold font-mono border-b-2 transition-all whitespace-nowrap ${activeSection === sec.id
                            ? 'border-teal-400 text-teal-300'
                            : 'border-transparent text-slate-400 hover:text-slate-200'
                            }`}
                    >
                        {sec.label}
                    </button>
                ))}
            </div>

            {/* Search Bar for Knowledge Tables */}
            {activeSection !== 'external' && (
                <div className="bg-deepslate/90 p-4 rounded-2xl border border-slate-700/80 shadow-xl flex items-center gap-3 backdrop-blur-xl">
                    <Search className="w-4 h-4 text-slate-400" />
                    <input
                        type="text"
                        placeholder={`Search ${activeSection}...`}
                        value={searchQuery}
                        onChange={(e) => setSearchQuery(e.target.value)}
                        className="flex-1 bg-midnight border border-slate-700 rounded-xl px-3.5 py-2 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-teal-500"
                    />
                    {loading && (
                        <span className="text-[11px] text-teal-400 font-mono font-bold flex items-center gap-1.5">
                            <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                            Searching...
                        </span>
                    )}
                </div>
            )}

            {/* Section 1: Abbreviations */}
            {activeSection === 'abbrevs' && (
                <div className="bg-deepslate/90 rounded-3xl border border-slate-700/80 shadow-2xl overflow-hidden backdrop-blur-xl">
                    <div className="overflow-x-auto">
                        <table className="w-full text-left text-xs">
                            <thead className="bg-midnight border-b border-slate-700/80 text-slate-400 font-bold uppercase text-[10px] tracking-wider font-mono">
                                <tr>
                                    <th className="p-4">Abbreviation</th>
                                    <th className="p-4">Possible Expansions</th>
                                    <th className="p-4">Domain Context</th>
                                    <th className="p-4">Source & Regional Context</th>
                                    <th className="p-4">Ambiguity Status</th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-700/60 font-medium">
                                {abbrevs.map((rec) => (
                                    <tr key={rec.abbreviation} className="hover:bg-midnight/50 transition-colors">
                                        <td className="p-4 font-bold text-teal-300 font-mono text-sm">{rec.abbreviation}</td>
                                        <td className="p-4 font-semibold text-slate-100">{rec.possible_expansions.join(' / ')}</td>
                                        <td className="p-4 text-slate-300">{rec.domain_context}</td>
                                        <td className="p-4 text-slate-400 font-mono text-[11px]">{rec.source} ({rec.language_regional_context || 'Standard'})</td>
                                        <td className="p-4">
                                            <span className={`px-2.5 py-1 rounded-lg font-mono font-bold text-[10px] inline-flex items-center gap-1 border ${rec.is_ambiguous ? 'bg-amber-500/10 text-amber-400 border-amber-500/30' : 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30'}`}>
                                                {rec.is_ambiguous ? <AlertTriangle className="w-3 h-3" /> : <CheckCircle2 className="w-3 h-3" />}
                                                {rec.is_ambiguous ? 'Ambiguous' : 'Unambiguous'}
                                            </span>
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </div>
            )}

            {/* Section 2: Drug Terminology */}
            {activeSection === 'drugs' && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {drugs.map((d) => (
                        <div key={d.generic_name} className="bg-deepslate/90 p-5 rounded-2xl border border-slate-700/80 shadow-xl space-y-3 text-xs backdrop-blur-xl">
                            <div className="flex justify-between items-start gap-2">
                                <div>
                                    <span className="font-bold text-sm text-slate-100 block">{d.generic_name}</span>
                                    <span className="text-slate-400 text-[11px] block mt-0.5">Form: {d.dosage_form || 'Tablet'} • {d.strength || 'Standard'} • Route: {d.route || 'Oral'}</span>
                                </div>
                                <span className="text-[10px] font-mono bg-teal-500/10 text-teal-300 font-bold px-2.5 py-1 rounded-lg border border-teal-500/30 whitespace-nowrap">{d.external_id || 'RxNorm Concept'}</span>
                            </div>
                            <div className="bg-midnight/80 p-3 rounded-xl border border-slate-700/80 text-[11px]">
                                <span className="font-bold text-slate-300 block mb-1">Brand Aliases (Indian Catalog):</span>
                                <p className="text-teal-300 font-mono">{d.brand_aliases.join(', ')}</p>
                            </div>
                            <span className="text-[10px] text-slate-500 block text-right font-mono">Source: {d.source}</span>
                        </div>
                    ))}
                </div>
            )}

            {/* Section 3: Clinical Concepts */}
            {activeSection === 'concepts' && (
                <div className="space-y-3">
                    {concepts.map((c) => (
                        <div key={c.concept_term} className="bg-deepslate/90 p-5 rounded-2xl border border-slate-700/80 shadow-xl space-y-2.5 text-xs backdrop-blur-xl">
                            <div className="flex justify-between items-center">
                                <span className="font-bold text-sm text-slate-100">{c.concept_term}</span>
                                <span className="font-mono text-[11px] bg-indigo-500/10 text-indigo-300 px-2.5 py-0.5 rounded-lg font-bold border border-indigo-500/30">{c.standard_id}</span>
                            </div>
                            <div className="grid grid-cols-2 gap-3 text-[11px] pt-1">
                                <div>
                                    <span className="text-slate-400 block mb-0.5">Synonyms:</span>
                                    <span className="font-semibold text-slate-200">{c.synonyms.join(', ')}</span>
                                </div>
                                <div>
                                    <span className="text-slate-400 block mb-0.5">Common Abbreviations:</span>
                                    <span className="font-semibold text-slate-200">{(c.abbreviations || []).join(', ') || 'N/A'}</span>
                                </div>
                            </div>
                        </div>
                    ))}
                </div>
            )}

            {/* Section 4: Live RxNorm / openFDA Service Test */}
            {activeSection === 'external' && (
                <div className="space-y-4">
                    <div className="bg-deepslate/90 p-5 rounded-3xl border border-slate-700/80 shadow-2xl space-y-3 backdrop-blur-xl">
                        <div className="flex items-center gap-2">
                            <Globe className="w-4 h-4 text-teal-400" />
                            <h3 className="font-bold text-sm text-slate-100">Server-Side External Terminology Adapter Live Tester</h3>
                        </div>
                        <div className="flex flex-col sm:flex-row gap-2">
                            <input
                                type="text"
                                value={extTerm}
                                onChange={(e) => setExtTerm(e.target.value)}
                                placeholder="Enter drug name (e.g. Augmentin, Paracetamol, Amoxicillin)..."
                                className="flex-1 px-4 py-2.5 text-xs bg-midnight border border-slate-700 rounded-2xl text-slate-100 placeholder-slate-500 outline-none focus:border-teal-500"
                            />
                            <button
                                onClick={handleExternalTest}
                                disabled={extLoading}
                                className="px-5 py-2.5 bg-teal-500 hover:bg-teal-400 text-white font-bold text-xs rounded-2xl shadow-md transition-colors disabled:opacity-50 flex items-center justify-center gap-2"
                            >
                                {extLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : null}
                                <span>{extLoading ? 'Querying External APIs...' : 'Execute Live Search'}</span>
                            </button>
                        </div>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                        {/* RxNorm Card */}
                        <div className="bg-deepslate/90 p-5 rounded-3xl border border-slate-700/80 shadow-2xl space-y-3 backdrop-blur-xl">
                            <div className="flex justify-between items-center border-b border-slate-700/80 pb-2.5">
                                <span className="font-bold text-slate-100">NIH RxNorm Terminology API</span>
                                <span className={`px-2.5 py-0.5 rounded-lg text-[10px] font-mono font-bold border ${rxnormRes?.data_availability === 'CONNECTED' ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30' : 'bg-slate-800 text-slate-400 border-slate-700'}`}>
                                    {rxnormRes?.data_availability || 'READY'}
                                </span>
                            </div>

                            {rxnormRes ? (
                                <div className="space-y-2 font-mono text-[11px] bg-midnight/80 p-3.5 rounded-2xl border border-slate-700/80">
                                    <div className="text-slate-300">Status: <span className="font-bold text-slate-100">{rxnormRes.status}</span></div>
                                    <div className="text-slate-300">RxCUI Concept ID: <span className="font-bold text-teal-300">{rxnormRes.rxcui || 'Not Found'}</span></div>
                                    <div className="text-slate-400">Source: {rxnormRes.source}</div>
                                    <div className="text-[10px] text-slate-500">Timestamp: {rxnormRes.last_updated}</div>
                                </div>
                            ) : (
                                <p className="text-slate-500 italic py-4 text-center">Run a search to test RxNorm server-side adapter.</p>
                            )}
                        </div>

                        {/* openFDA Card */}
                        <div className="bg-deepslate/90 p-5 rounded-3xl border border-slate-700/80 shadow-2xl space-y-3 backdrop-blur-xl">
                            <div className="flex justify-between items-center border-b border-slate-700/80 pb-2.5">
                                <span className="font-bold text-slate-100">openFDA Drug Labeling API</span>
                                <span className={`px-2.5 py-0.5 rounded-lg text-[10px] font-mono font-bold border ${openfdaRes?.data_availability === 'CONNECTED' ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30' : 'bg-slate-800 text-slate-400 border-slate-700'}`}>
                                    {openfdaRes?.data_availability || 'READY'}
                                </span>
                            </div>

                            {openfdaRes ? (
                                <div className="space-y-2 text-[11px] bg-midnight/80 p-3.5 rounded-2xl border border-slate-700/80">
                                    <div className="text-slate-300">Status: <span className="font-bold text-slate-100">{openfdaRes.status}</span></div>
                                    {openfdaRes.label_info ? (
                                        <>
                                            <div className="text-slate-300">Brand: <span className="font-bold text-slate-100">{openfdaRes.label_info.brand_name}</span></div>
                                            <div className="text-slate-300">Generic: <span className="font-bold text-teal-300 font-mono">{openfdaRes.label_info.generic_name}</span></div>
                                            <div className="text-slate-400">Active Ingredient: {openfdaRes.label_info.active_ingredient}</div>
                                            <div className="text-[10px] text-slate-400 bg-deepslate p-2.5 rounded-xl border border-slate-700/80 mt-1">Warnings: {openfdaRes.label_info.warnings}</div>
                                        </>
                                    ) : (
                                        <div className="text-slate-500 italic">No openFDA product label found for this exact query.</div>
                                    )}
                                </div>
                            ) : (
                                <p className="text-slate-500 italic py-4 text-center">Run a search to test openFDA server-side adapter.</p>
                            )}
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
};
