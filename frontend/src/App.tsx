import { useEffect, useState } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { checkBackendHealth } from './services/api';
import { Header } from './components/Header';
import { Sidebar } from './components/Sidebar';

import { Dashboard } from './pages/Dashboard';
import { NewPrescription } from './pages/NewPrescription';
import { PrescriptionReader } from './pages/PrescriptionReader';
import { MedicineMatching } from './pages/MedicineMatching';
import { PharmacistWorkbench } from './pages/PharmacistWorkbench';
import { PharmacyComparison } from './pages/PharmacyComparison';
import { SystemHealth } from './pages/SystemHealth';
import { AuditHistory } from './pages/AuditHistory';
import { MedicalKnowledge } from './pages/MedicalKnowledge';
import { Settings } from './pages/Settings';

export default function App() {
    const [backendConnected, setBackendConnected] = useState<boolean | null>(null);

    useEffect(() => {
        checkBackendHealth().then((status) => setBackendConnected(status));
        const interval = setInterval(() => {
            checkBackendHealth().then((status) => setBackendConnected(status));
        }, 10000);
        return () => clearInterval(interval);
    }, []);

    return (
        <BrowserRouter>
            <div className="flex min-h-screen bg-slate-950 font-sans text-slate-100 selection:bg-teal-500 selection:text-white">
                {/* Navigation Sidebar */}
                <Sidebar />

                {/* Main Content Area */}
                <div className="flex-1 flex flex-col min-w-0">
                    <Header backendConnected={backendConnected} activeReviewer="PHARMACIST_001" />

                    <main className="flex-1 p-6 overflow-y-auto">
                        <Routes>
                            <Route path="/" element={<Navigate to="/dashboard" replace />} />
                            <Route path="/dashboard" element={<Dashboard />} />
                            <Route path="/prescriptions/new" element={<NewPrescription />} />
                            <Route path="/prescriptions/:scanId" element={<PrescriptionReader />} />
                            <Route path="/prescriptions/:scanId/medicines" element={<MedicineMatching />} />
                            <Route path="/reviews" element={<PharmacistWorkbench />} />
                            <Route path="/medical-knowledge" element={<MedicalKnowledge />} />
                            <Route path="/pharmacies" element={<PharmacyComparison />} />
                            <Route path="/system/health" element={<SystemHealth />} />
                            <Route path="/audit" element={<AuditHistory />} />
                            <Route path="/settings" element={<Settings />} />
                            <Route path="*" element={<Navigate to="/dashboard" replace />} />
                        </Routes>
                    </main>
                </div>
            </div>
        </BrowserRouter>
    );
}
