import React from 'react';

export interface PipelineStepInfo {
    id: number;
    name: string;
    description: string;
    status: 'completed' | 'active' | 'pending' | 'warning';
    badge: string;
    details?: string;
}

interface PipelineStepperProps {
    currentStep?: number;
    activeTab?: string;
    onStepClick?: (stepId: number) => void;
}

export const PIPELINE_STEPS: PipelineStepInfo[] = [
    { id: 1, name: '1. Input Image', description: 'Multipart FastAPI upload & MIME validation', status: 'completed', badge: 'FastAPI' },
    { id: 2, name: '2. Preprocessing', description: 'OpenCV CLAHE, Deskewing & Thresholding', status: 'completed', badge: 'OpenCV' },
    { id: 3, name: '3. Segmentation', description: 'Projection profiling line band extraction', status: 'completed', badge: 'V2 Detector' },
    { id: 4, name: '4. OCR Ensemble', description: 'TrOCR Beam Search + PaddleOCR PP-OCRv5', status: 'completed', badge: 'TrOCR + Paddle' },
    { id: 5, name: '5. Fusion & Vision', description: 'Multi-Model Gemini Fallback & RapidFuzz', status: 'completed', badge: 'Gemini + Fuzz' },
    { id: 6, name: '6. Clinical Parsing', description: 'Regex field extraction & dosage normalizer', status: 'completed', badge: 'Regex Engine' },
    { id: 7, name: '7. Candidate Search', description: '253k Drug Catalog + RxNorm + openFDA APIs', status: 'completed', badge: '253k + RxNorm' },
    { id: 8, name: '8. 15-Field Validation', description: 'Schema checking & safety boundary rules', status: 'completed', badge: '15-Field Schema' },
    { id: 9, name: '9. Pharmacist Review', description: 'Signed review action & audit logging', status: 'active', badge: 'Workbench' },
    { id: 10, name: '10. Generic Engine', description: 'Ingredient composition & pack pricing', status: 'completed', badge: 'Generic Match' },
    { id: 11, name: '11. Cost Optimization', description: 'MRP calculation & pharmacy routing', status: 'completed', badge: 'Savings INR' },
    { id: 12, name: '12. Structured Storage', description: 'SQLite persistence & React Dashboard', status: 'completed', badge: 'SQLite DB' }
];

export const PipelineStepper: React.FC<PipelineStepperProps> = ({ currentStep = 8, onStepClick }) => {
    return (
        <div className="bg-deepslate/90 border border-slate-700/80 rounded-2xl p-5 shadow-xl backdrop-blur-xl">
            <div className="flex flex-col md:flex-row justify-between items-start md:items-center mb-4 gap-2">
                <div>
                    <h3 className="text-xs font-extrabold uppercase tracking-wider text-teal-400 flex items-center gap-2">
                        <span className="w-2 h-2 rounded-full bg-teal-400 animate-ping"></span>
                        12-Layer Clinical Processing Pipeline
                    </h3>
                    <p className="text-xs text-slate-300 mt-0.5">
                        End-to-end transparent multimodal execution pipeline from RAW scan to verified pharmacy delivery.
                    </p>
                </div>
                <span className="bg-teal-500/15 text-teal-300 border border-teal-500/30 text-[11px] font-mono font-bold px-3 py-1 rounded-full">
                    Active Step: Layer {currentStep} / 12
                </span>
            </div>

            {/* Horizontal 12-Step Visual Flow */}
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 xl:grid-cols-12 gap-2">
                {PIPELINE_STEPS.map((step) => {
                    const isPassed = step.id <= currentStep;
                    const isActive = step.id === currentStep;

                    return (
                        <button
                            key={step.id}
                            onClick={() => onStepClick && onStepClick(step.id)}
                            className={`flex flex-col justify-between p-2.5 rounded-xl border text-left transition-all duration-200 cursor-pointer ${isActive
                                ? 'bg-teal-500/15 border-teal-500 shadow-md ring-1 ring-gold-400/30 scale-[1.02]'
                                : isPassed
                                    ? 'bg-deepslate/60 border-slate-700/80 hover:bg-deepslate hover:border-teal-500/50'
                                    : 'bg-midnight/50 border-slate-800/80 opacity-50'
                                }`}
                        >
                            <div className="flex justify-between items-center mb-1.5">
                                <span className={`text-[10px] font-extrabold font-mono rounded-full w-5 h-5 flex items-center justify-center ${isActive
                                    ? 'bg-teal-500 text-white shadow-sm shadow-teal-500/50'
                                    : isPassed
                                        ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/40'
                                        : 'bg-slate-800 text-slate-500'
                                    }`}>
                                    {step.id}
                                </span>
                                <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-midnight/80 text-slate-400 border border-slate-800">
                                    {step.badge}
                                </span>
                            </div>

                            <div>
                                <p className={`text-[11px] font-bold truncate ${isActive ? 'text-teal-300' : isPassed ? 'text-slate-100' : 'text-slate-400'}`}>
                                    {step.name.replace(/^\d+\.\s*/, '')}
                                </p>
                                <p className="text-[9px] text-slate-400 truncate mt-0.5">
                                    {step.description}
                                </p>
                            </div>
                        </button>
                    );
                })}
            </div>
        </div>
    );
};
