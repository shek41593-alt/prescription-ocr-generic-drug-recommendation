from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .api import health, prescriptions, medicines, generics, prices, pharmacies
from .core.config import settings
from fastapi.responses import JSONResponse

app = FastAPI(title=settings.PROJECT_NAME, version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "INTERNAL_ERROR", "message": "An unexpected error occurred."}}
    )

app.include_router(health.router, prefix="/api/v1")
app.include_router(prescriptions.router, prefix="/api/v1/prescriptions")
app.include_router(medicines.router, prefix="/api/v1/medicines")
app.include_router(generics.router, prefix="/api/v1/generics")
app.include_router(prices.router, prefix="/api/v1/prices")
app.include_router(pharmacies.router, prefix="/api/v1/pharmacies")

@app.get("/")
def read_root():
    return {"message": "Welcome to AI Prescription Reader API"}

@app.get("/health")
def read_health():
    return {"status": "ok", "service": "ai-prescription-reader", "phase": 1}
