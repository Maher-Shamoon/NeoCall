# app/api/calls.py
"""
REST endpoints for call logs.
Consumed by Next.js dashboard.

Business admins filter by their neocall_number.
Super admin sees all calls.
"""
from fastapi import APIRouter, Depends, HTTPException, Query
from app.core.database import mongodb
from app.core.security import verify_api_key
from bson import ObjectId


router = APIRouter(prefix="/api/calls", tags=["Calls"])


@router.get("/", summary="List calls — filter by neocall_number for business view")
async def list_calls(
    neocall_number: str = Query(None, description="Filter calls for a specific business number"),
    limit: int          = Query(50,   description="Max results to return"),
    _: str              = Depends(verify_api_key),
):
    """
    Super admin: GET /api/calls/
    Business (Aero): GET /api/calls/?neocall_number=+923001234567
    """
    if neocall_number:
        calls = await mongodb.get_calls_for_business(neocall_number, limit=limit)
    else:
        calls = await mongodb.get_all_calls(limit=limit)
    return {"calls": calls, "count": len(calls)}


@router.get("/summary", summary="Aggregate metrics — scoped to business or platform-wide")
async def calls_summary(
    neocall_number: str = Query(None, description="Scope to a specific business number"),
    _: str              = Depends(verify_api_key),
):
    """
    Super admin: GET /api/calls/summary
    Business:    GET /api/calls/summary?neocall_number=+923001234567
    """
    return await mongodb.get_summary(neocall_number=neocall_number)


@router.get("/{stream_sid}", summary="Single call detail with full transcript")
async def get_call(stream_sid: str, _: str = Depends(verify_api_key)):
    doc = await mongodb.get_call(stream_sid)
    if not doc:
        raise HTTPException(status_code=404, detail="Call not found")
    return doc



# app/api/calls.py — ADD at the bottom (keep existing routes unchanged)

# from bson import ObjectId

@router.get("/campaigns", summary="List campaigns for a business or all")
async def list_campaigns(
    user_id: str = Query(None),
    limit:   int = Query(50),
    _: str       = Depends(verify_api_key),
):
    db     = mongodb.get_db()
    filter = {}
    if user_id:
        filter["userId"] = user_id

    cursor = db.outboundcampaigns.find(
        filter,
        {"contacts": 0}    # exclude contacts for list view
    ).sort("started_at", -1).limit(limit)

    campaigns = await cursor.to_list(length=limit)
    for c in campaigns:
        c["_id"] = str(c["_id"])

    return {"campaigns": campaigns, "count": len(campaigns)}


@router.get("/campaigns/{campaign_id}", summary="Full campaign with all contacts")
async def get_campaign(campaign_id: str, _: str = Depends(verify_api_key)):
    db  = mongodb.get_db()
    doc = await db.outboundcampaigns.find_one({"_id": ObjectId(campaign_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="Campaign not found")
    doc["_id"] = str(doc["_id"])
    return doc


@router.get("/campaigns/{campaign_id}/contacts",
            summary="Contact-level breakdown, filterable by status")
async def get_campaign_contacts(
    campaign_id: str,
    status: str = Query(None,
                        description="scheduled | in_progress | completed | failed"),
    _: str      = Depends(verify_api_key),
):
    db  = mongodb.get_db()
    doc = await db.outboundcampaigns.find_one(
        {"_id": ObjectId(campaign_id)}, {"contacts": 1}
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Campaign not found")

    contacts = doc.get("contacts", [])
    if status:
        contacts = [c for c in contacts if c.get("status") == status]

    return {"campaign_id": campaign_id, "contacts": contacts, "count": len(contacts)}






# app/api/calls.py — ADD at bottom

from pydantic import BaseModel
from brain.outbound_campaign import (
    start_campaign, stop_campaign,
    fetch_and_validate_csv
)
from bson import ObjectId


class StartCampaignRequest(BaseModel):
    campaignFileId: str
    userId:         str


class StopCampaignRequest(BaseModel):
    campaignId: str


@router.post("/start-call-campaign",
             summary="Start an outbound call campaign")
async def api_start_campaign(
    payload: StartCampaignRequest,
    _: str = Depends(verify_api_key),
):
    """
    Frontend calls this when user clicks 'Start Campaign'.
    Validates CSV, creates campaign doc, begins calling.
    """
    try:
        result = await start_campaign(
            payload.campaignFileId, payload.userId
        )
        return {"success": True, **result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stop-call-campaign",
             summary="Stop a running outbound campaign")
async def api_stop_campaign(
    payload: StopCampaignRequest,
    _: str = Depends(verify_api_key),
):
    """Frontend calls this when user clicks 'Stop Campaign'."""
    result = await stop_campaign(payload.campaignId)
    return {"success": True, **result}


@router.get("/campaigns",
            summary="List campaigns for a user")
async def list_campaigns(
    user_id: str = Query(None),
    limit:   int = Query(50),
    _: str       = Depends(verify_api_key),
):
    db     = mongodb.get_db()
    filter = {}
    if user_id:
        filter["userId"] = user_id
    cursor = db.outboundcampaigns.find(
        filter, {"contacts": 0}
    ).sort("started_at", -1).limit(limit)
    campaigns = await cursor.to_list(length=limit)
    for c in campaigns:
        c["_id"] = str(c["_id"])
    return {"campaigns": campaigns, "count": len(campaigns)}


@router.get("/campaigns/{campaign_id}",
            summary="Full campaign with all contacts")
async def get_campaign(campaign_id: str, _: str = Depends(verify_api_key)):
    db  = mongodb.get_db()
    doc = await db.outboundcampaigns.find_one({"_id": ObjectId(campaign_id)})
    if not doc:
        raise HTTPException(404, "Campaign not found")
    doc["_id"] = str(doc["_id"])
    return doc


@router.get("/campaigns/{campaign_id}/contacts",
            summary="Contacts filtered by status")
async def get_campaign_contacts(
    campaign_id: str,
    status: str = Query(None),
    _: str      = Depends(verify_api_key),
):
    db  = mongodb.get_db()
    doc = await db.outboundcampaigns.find_one(
        {"_id": ObjectId(campaign_id)}, {"contacts": 1}
    )
    if not doc:
        raise HTTPException(404, "Campaign not found")
    contacts = doc.get("contacts", [])
    if status:
        contacts = [c for c in contacts if c.get("status") == status]
    return {"campaign_id": campaign_id, "contacts": contacts, "count": len(contacts)}