import React, { useEffect, useState } from 'react';
import { BrowserRouter, Routes, Route, Link } from 'react-router-dom';
import { checkBackendHealth } from './services/api';

const Home = () => <div><h2>Home</h2><p>Welcome to AI Prescription Reader</p></div>;

const Scan = () => {
    return (
        <div className="p-4 border rounded relative">
            <h2 className="text-xl font-bold mb-2">Prescription Scanner</h2>
            <button className="bg-blue-500 text-white px-4 py-2 rounded mb-4">Upload Image</button>
            <div className="border border-dashed p-10 text-center mb-4">
                Camera/Capture placeholder
            </div>
            <p className="text-sm text-gray-500">Supported formats: JPG, PNG</p>
            <p className="text-red-500 mt-4 text-sm font-semibold">OCR will be connected in a later phase</p>
        </div>
    );
};

const Processing = () => <div><h2>Processing</h2><p>Analysis in progress... (Simulated for Phase 1)</p></div>;
const Results = () => <div><h2>Results</h2><p>No OCR implementation exists yet.</p></div>;
const Verification = () => <div><h2>Verification</h2><p>Verify extracted medicines here.</p></div>;
const History = () => <div><h2>Prescription History</h2><p>No real data implemented.</p></div>;

function App() {
    const [backendStatus, setBackendStatus] = useState<boolean | null>(null);

    useEffect(() => {
        checkBackendHealth().then(status => setBackendStatus(status));
    }, []);

    return (
        <BrowserRouter>
            <div className="min-h-screen bg-gray-100 flex flex-col p-4 w-full">
                <header className="bg-white shadow p-4 mb-4 rounded flex justify-between items-center w-full">
                    <h1 className="text-2xl font-bold">AI Prescription Reader Analyzer</h1>
                    <div>
                        <span className={`text-sm font-bold p-2 rounded ${backendStatus === null ? 'bg-gray-200 text-gray-600' : backendStatus ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'}`}>
                            {backendStatus === null ? 'Checking Backend...' : backendStatus ? 'Backend: Connected' : 'Backend: Offline'}
                        </span>
                    </div>
                </header>

                <nav className="flex gap-4 mb-4">
                    <Link to="/" className="text-blue-600 hover:underline">Home</Link>
                    <Link to="/scan" className="text-blue-600 hover:underline">Scan/Upload</Link>
                    <Link to="/processing" className="text-blue-600 hover:underline">Processing</Link>
                    <Link to="/results" className="text-blue-600 hover:underline">Results</Link>
                    <Link to="/verification" className="text-blue-600 hover:underline">Verification</Link>
                    <Link to="/history" className="text-blue-600 hover:underline">History</Link>
                </nav>

                <main className="flex-grow bg-white p-6 shadow rounded">
                    <Routes>
                        <Route path="/" element={<Home />} />
                        <Route path="/scan" element={<Scan />} />
                        <Route path="/processing" element={<Processing />} />
                        <Route path="/results" element={<Results />} />
                        <Route path="/verification" element={<Verification />} />
                        <Route path="/history" element={<History />} />
                    </Routes>
                </main>
            </div>
        </BrowserRouter>
    );
}

export default App;
