import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
    UploadCloud,
    ZoomIn,
    ZoomOut,
    RotateCw,
    Trash2,
    FileImage,
    AlertCircle,
    CheckCircle2
} from 'lucide-react';
import { scanPrescription } from '../services/api';

export const NewPrescription = () => {
    const navigate = useNavigate();
    const [selectedFile, setSelectedFile] = useState<File | null>(null);
    const [previewUrl, setPreviewUrl] = useState<string | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [zoomLevel, setZoomLevel] = useState(1);
    const [rotation, setRotation] = useState(0);

    const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
        if (e.target.files && e.target.files[0]) {
            const file = e.target.files[0];
            if (!['image/jpeg', 'image/png', 'image/jpg'].includes(file.type)) {
                setError('Unsupported file type. Please upload a JPG or PNG prescription image.');
                return;
            }
            setSelectedFile(file);
            setPreviewUrl(URL.createObjectURL(file));
            setError(null);
        }
    };

    const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
        e.preventDefault();
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            const file = e.dataTransfer.files[0];
            if (!['image/jpeg', 'image/png', 'image/jpg'].includes(file.type)) {
                setError('Unsupported file type. Please upload a JPG or PNG prescription image.');
                return;
            }
            setSelectedFile(file);
            setPreviewUrl(URL.createObjectURL(file));
            setError(null);
        }
    };

    const handleScan = async () => {
        if (!selectedFile) {
            setError('Please select or drag a prescription image file.');
            return;
        }

        setLoading(true);
        setError(null);

        try {
            const result = await scanPrescription(selectedFile);
            setLoading(false);
            navigate(`/prescriptions/${result.scan_id}`);
        } catch (err: any) {
            setError(err.message || 'Scan execution failed on server.');
            setLoading(false);
        }
    };

    return (
        <div className="max-w-4xl mx-auto space-y-6">
            <div className="border-b border-slate-700/80 pb-4">
                <div className="flex items-center gap-2 mb-1.5">
                    <span className="bg-teal-500/15 border border-teal-500/30 text-teal-300 text-[10px] font-mono font-bold px-2 py-0.5 rounded-full uppercase">
                        Layer 1-3 Ingestion
                    </span>
                    <span className="bg-gold-500/10 border border-gold-400/30 text-gold-300 text-[10px] font-mono font-bold px-2 py-0.5 rounded-full uppercase">
                        Multipart MIME Validated
                    </span>
                </div>
                <h2 className="text-2xl font-black text-slate-100">Upload & Scan Prescription</h2>
                <p className="text-slate-300 text-xs mt-1">
                    Upload an Indian handwritten or printed prescription image for TrOCR + PaddleOCR extraction, Gemini contextual analysis, and 253k KB generic drug candidate matching.
                </p>
            </div>

            {error && (
                <div className="bg-rose-950/60 border border-rose-800 text-rose-300 p-4 rounded-xl text-xs font-semibold flex items-center gap-2">
                    <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                    <span>{error}</span>
                </div>
            )}

            {/* Dropzone Container */}
            <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleDrop}
                className={`border-2 border-dashed rounded-3xl p-8 text-center transition-all bg-deepslate/90 backdrop-blur-xl ${selectedFile ? 'border-teal-500 ring-1 ring-gold-400/30' : 'border-slate-700/80 hover:border-teal-500/60'
                    }`}
            >
                {!previewUrl ? (
                    <div className="space-y-4 py-6">
                        <div className="w-16 h-16 bg-teal-500/15 text-teal-300 border border-teal-500/30 rounded-2xl flex items-center justify-center mx-auto shadow-inner">
                            <UploadCloud className="w-8 h-8 text-teal-400" />
                        </div>
                        <div>
                            <p className="text-base font-bold text-slate-200">Drag & Drop Prescription Image</p>
                            <p className="text-xs text-slate-400 mt-1">Supports JPEG, JPG, and PNG files up to 10MB</p>
                        </div>
                        <label className="inline-flex items-center gap-2 bg-teal-500 hover:bg-teal-400 text-white font-bold px-6 py-2.5 rounded-xl text-xs cursor-pointer shadow-md shadow-teal-500/20 transition-all hover:scale-[1.02] active:scale-[0.98]">
                            <FileImage className="w-4 h-4" />
                            <span>Browse Image File</span>
                            <input type="file" accept="image/jpeg,image/png,image/jpg" className="hidden" onChange={handleFileSelect} />
                        </label>
                    </div>
                ) : (
                    <div className="space-y-4">
                        <div className="flex justify-between items-center bg-midnight/70 p-3 rounded-xl border border-slate-700/80">
                            <span className="text-xs font-semibold text-slate-200 truncate max-w-md flex items-center gap-2">
                                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                                <span>{selectedFile?.name}</span>
                                <span className="text-[11px] font-mono text-slate-400">({(selectedFile!.size / 1024).toFixed(1)} KB)</span>
                            </span>
                            <div className="flex gap-2">
                                <button
                                    onClick={() => setZoomLevel((z) => Math.min(z + 0.25, 2.5))}
                                    className="px-2.5 py-1.5 bg-deepslate border border-slate-700 text-slate-200 rounded-lg text-xs font-semibold hover:border-teal-500/50 flex items-center gap-1"
                                    title="Zoom In"
                                >
                                    <ZoomIn className="w-3.5 h-3.5 text-teal-400" />
                                    <span>Zoom +</span>
                                </button>
                                <button
                                    onClick={() => setZoomLevel((z) => Math.max(z - 0.25, 0.75))}
                                    className="px-2.5 py-1.5 bg-deepslate border border-slate-700 text-slate-200 rounded-lg text-xs font-semibold hover:border-teal-500/50 flex items-center gap-1"
                                    title="Zoom Out"
                                >
                                    <ZoomOut className="w-3.5 h-3.5 text-teal-400" />
                                    <span>Zoom -</span>
                                </button>
                                <button
                                    onClick={() => setRotation((r) => (r + 90) % 360)}
                                    className="px-2.5 py-1.5 bg-deepslate border border-slate-700 text-slate-200 rounded-lg text-xs font-semibold hover:border-teal-500/50 flex items-center gap-1"
                                    title="Rotate Clockwise"
                                >
                                    <RotateCw className="w-3.5 h-3.5 text-teal-400" />
                                    <span>Rotate</span>
                                </button>
                                <button
                                    onClick={() => {
                                        setSelectedFile(null);
                                        setPreviewUrl(null);
                                        setZoomLevel(1);
                                        setRotation(0);
                                    }}
                                    className="px-2.5 py-1.5 bg-rose-950/60 border border-rose-800 text-rose-300 rounded-lg text-xs font-semibold hover:bg-rose-900/60 flex items-center gap-1"
                                >
                                    <Trash2 className="w-3.5 h-3.5 text-rose-400" />
                                    <span>Remove</span>
                                </button>
                            </div>
                        </div>

                        {/* Image Preview Window */}
                        <div className="overflow-auto max-h-[400px] border border-slate-700/80 rounded-2xl bg-midnight/90 flex justify-center items-center p-4">
                            <img
                                src={previewUrl}
                                alt="Prescription Preview"
                                style={{
                                    transform: `scale(${zoomLevel}) rotate(${rotation}deg)`,
                                    transition: 'transform 0.2s ease-in-out'
                                }}
                                className="max-h-[350px] object-contain rounded-lg shadow-2xl"
                            />
                        </div>
                    </div>
                )}
            </div>

            {/* Submit / Progress Actions */}
            <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-4 bg-deepslate/90 p-5 rounded-2xl border border-slate-700/80 shadow-lg backdrop-blur-xl">
                <div className="text-xs text-slate-400">
                    <p className="font-bold text-slate-200">Phase 58 Production Pipeline</p>
                    <p className="mt-0.5">TrOCR + PaddleOCR Dual Engine • Gemini Context Analyzer • 253k KB Retrieval</p>
                </div>

                <button
                    onClick={handleScan}
                    disabled={!selectedFile || loading}
                    className={`px-8 py-3 rounded-xl text-xs font-bold shadow-md transition-all ${!selectedFile || loading
                        ? 'bg-slate-800 text-slate-500 cursor-not-allowed border border-slate-700'
                        : 'bg-teal-500 hover:bg-teal-400 text-white font-bold shadow-teal-500/20 hover:scale-[1.02] active:scale-[0.98]'
                        }`}
                >
                    {loading ? (
                        <div className="flex items-center gap-2">
                            <div className="animate-spin rounded-full h-4 w-4 border-2 border-white border-t-transparent" />
                            <span>Processing Dual OCR + Gemini...</span>
                        </div>
                    ) : (
                        'Scan & Process Prescription'
                    )}
                </button>
            </div>
        </div>
    );
};

