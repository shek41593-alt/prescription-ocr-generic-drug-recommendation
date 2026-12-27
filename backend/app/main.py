import sys
import os
from dotenv import load_dotenv

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
root_dir = os.path.abspath(os.path.join(backend_dir, ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)
if root_dir not in sys.path:
    sys.path.insert(1, root_dir)

# Load root .env file
dotenv_path = os.path.join(root_dir, ".env")
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path)
else:
    load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .api import health, prescriptions, medicines, generics, prices, pharmacies, dashboard, audit, medical_knowledge, auth
from .core.config import settings

app = FastAPI(title=settings.PROJECT_NAME, version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "INTERNAL_ERROR", "message": f"An unexpected error occurred: {str(exc)}"}}
    )

app.include_router(health.router, prefix="/api/v1")
app.include_router(auth.router, prefix="/api/v1/auth")
app.include_router(dashboard.router, prefix="/api/v1/dashboard")
app.include_router(prescriptions.router, prefix="/api/v1/prescriptions")
app.include_router(medicines.router, prefix="/api/v1/medicines")
app.include_router(generics.router, prefix="/api/v1/generics")
app.include_router(prices.router, prefix="/api/v1/prices")
app.include_router(pharmacies.router, prefix="/api/v1/pharmacies")
app.include_router(audit.router, prefix="/api/v1/audit")
app.include_router(medical_knowledge.router)

try:
    from prescription_service import router as unseen_rx_router
    app.include_router(unseen_rx_router, prefix="/api/v1")
except Exception as e:
    pass

@app.get("/")
def read_root():
    return {"message": "Welcome to AI Prescription Reader API"}

@app.get("/health")
def read_health():
    return {"status": "ok", "service": "ai-prescription-reader", "phase": 58}
