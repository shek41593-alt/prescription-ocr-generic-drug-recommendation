export const checkBackendHealth = async () => {
    const baseUrl = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
    try {
        const response = await fetch(`${baseUrl}/api/v1/health`);
        if (!response.ok) {
            return false;
        }
        const data = await response.json();
        return data.status === "ok";
    } catch (e) {
        return false;
    }
}
