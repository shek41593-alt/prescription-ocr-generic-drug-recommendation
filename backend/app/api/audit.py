"""
FastAPI Audit Logs Router
Serves audit history records from the persistent store.
"""
from typing import Optional
from fastapi import APIRouter, Query
from backend.app.db.persistence import db

router = APIRouter()

@router.get("/logs")
def list_audit_logs(scan_id: Optional[str] = Query(None)):
    """
    Returns list of recorded pharmacist review audit actions.
    """
    logs = db.list_audit_records()
    if scan_id:
        logs = [l for l in logs if l.get("scan_id") == scan_id]
    
    return {
        "count": len(logs),
        "audit_logs": sorted(logs, key=lambda x: x.get("timestamp", ""), reverse=True)
    }
