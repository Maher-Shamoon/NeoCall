# brain/outbound_campaign.py

import os
import io
import re
import csv
import time
import asyncio
import requests
import threading
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from bson import ObjectId
from pymongo import MongoClient
from twilio.rest import Client as TwilioClient
from twilio.base.exceptions import TwilioRestException

# ── Config ─────────────────────────────────────────────────────────────────────
MAX_CONCURRENT      = 3      # max simultaneous outbound calls
CALL_TIMEOUT        = 30     # seconds Twilio waits for pickup
RETRY_DELAYS        = [0, 2 * 3600, 4 * 3600]  # 0h, 2h, 4h between attempts
DB_NAME             = "neocall"
CAMPAIGN_FILES_COL  = "outboundcampaignfiles"
CAMPAIGNS_COL       = "outboundcampaigns"
USERS_COL           = "users"

VALID_PURPOSES = {
    "payment_reminder", "appointment", "survey",
    "sales_followup", "general"
}

# ── Singletons ─────────────────────────────────────────────────────────────────
_mongo_client  = None
_db            = None
_twilio_client = None

# Active campaigns: campaignId → asyncio.Event (stop flag)
_active_campaigns: dict[str, asyncio.Event] = {}
_event_loop: asyncio.AbstractEventLoop      = None


def _get_db():
    global _mongo_client, _db
    if _db is None:
        _mongo_client = MongoClient(os.getenv("MONGODB_URI"))
        _db           = _mongo_client[DB_NAME]
    return _db


def _get_twilio():
    global _twilio_client
    if _twilio_client is None:
        _twilio_client = TwilioClient(
            os.getenv("TWILIO_ACCOUNT_SID"),
            os.getenv("TWILIO_AUTH_TOKEN")
        )
    return _twilio_client


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Phone normalization ────────────────────────────────────────────────────────
def _normalize_phone(raw: str) -> str:
    if not raw:
        return ""
    raw = str(raw).strip()

    # Scientific notation (Excel: 9.23001E+11)
    if re.match(r"^[+]?\d+\.?\d*[eE][+\-]\d+$", raw.replace(" ", "")):
        try:
            raw = str(int(float(raw)))
        except Exception:
            return ""

    has_plus = raw.lstrip().startswith("+")
    digits   = re.sub(r"\D", "", raw)
    if not digits:
        return ""
    if digits.startswith("00"):
        digits = digits[2:]
    return ("+" if has_plus else "+") + digits


def _validate_phone(raw: str) -> tuple[bool, str]:
    norm = _normalize_phone(raw)
    if not norm:
        return False, "missing_phone_number"
    if not re.match(r"^\+\d{7,15}$", norm):
        return False, f"invalid_phone_format: {norm}"
    return True, norm


# ── CSV ────────────────────────────────────────────────────────────────────────
def _detect_delimiter(text: str) -> str:
    line = text.split("\n")[0]
    if line.count("\t") >= line.count(","):
        return "\t"
    return ";"  if line.count(";") > line.count(",") else ","


def _normalize_col(col: str) -> str:
    return re.sub(r"[\s\-]+", "_", col.strip().lower())


def _validate_scheduled_time(raw: str, tz_str: str) -> tuple[bool, datetime | None, str]:
    try:
        tz = ZoneInfo(tz_str)
    except (ZoneInfoNotFoundError, Exception):
        tz = timezone.utc
    try:
        dt = datetime.fromisoformat(raw.strip())
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        return True, dt.astimezone(timezone.utc), ""
    except Exception as e:
        return False, None, f"invalid_scheduled_time: {e}"


def fetch_and_validate_csv(storage_url: str) -> tuple[list[dict], list[dict]]:
    resp     = requests.get(storage_url, timeout=15)
    resp.raise_for_status()
    raw_text = resp.content.decode("utf-8-sig")
    delim    = _detect_delimiter(raw_text)
    print(f"[CAMP] CSV delimiter: {repr(delim)}")

    reader = csv.DictReader(io.StringIO(raw_text), delimiter=delim)
    if not reader.fieldnames:
        raise ValueError("CSV empty or no headers")

    norm_fields = [_normalize_col(f) for f in reader.fieldnames]
    print(f"[CAMP] Columns: {norm_fields}")

    phone_aliases = {
        "phone_number", "phone", "mobile", "mobile_number",
        "contact_number", "number", "tel", "telephone"
    }
    phone_col = next((c for c in norm_fields if c in phone_aliases), None)
    if not phone_col:
        raise ValueError(
            f"No phone column found. Got: {norm_fields}. "
            f"Expected one of: {phone_aliases}"
        )

    other_required = {
        "first_name", "last_name", "call_purpose", "language",
        "timezone", "scheduled_time", "max_attempts", "agent_notes"
    }
    missing = other_required - set(norm_fields)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    valid, failed = [], []

    for i, row in enumerate(
        csv.DictReader(io.StringIO(raw_text), delimiter=delim)
    ):
        row        = {_normalize_col(k): str(v).strip() for k, v in row.items()}
        contact_id = str(i + 1)
        errors     = []

        phone_ok, phone_val = _validate_phone(row.get(phone_col, ""))
        if not phone_ok:
            errors.append(phone_val)
            phone = row.get(phone_col, "")
        else:
            phone = phone_val

        tz_str   = row.get("timezone", "UTC")
        raw_time = row.get("scheduled_time", "")
        time_ok, sched_utc, time_err = _validate_scheduled_time(raw_time, tz_str)
        if not time_ok:
            errors.append(time_err)
            sched_utc = None

        try:
            max_att = max(1, int(float(row.get("max_attempts", "1"))))
        except Exception:
            errors.append("invalid_max_attempts")
            max_att = 1

        purpose = row.get("call_purpose", "general").lower()
        if purpose not in VALID_PURPOSES:
            purpose = "general"

        base = {
            "contact_id":     contact_id,
            "phone":          phone,
            "first_name":     row.get("first_name", ""),
            "last_name":      row.get("last_name", ""),
            "email":          row.get("email", ""),
            "call_purpose":   purpose,
            "language":       row.get("language", "en"),
            "timezone":       tz_str,
            "scheduled_time": sched_utc.isoformat() if sched_utc else raw_time,
            "scheduled_ts":   sched_utc.timestamp() if sched_utc else None,
            "max_attempts":   max_att,
            "attempts_made":  0,
            "agent_notes":    row.get("agent_notes", ""),
            "called_at":      None,
            "call_sid":       None,
            "stream_sid":     None,
            "failure_reason": None,
        }

        if errors:
            base["status"] = "failed"
            base["failure_reason"] = " | ".join(errors)
            failed.append(base)
            print(f"[CAMP] [WARN] Row {contact_id} invalid: {errors}")
        else:
            base["status"] = "scheduled"
            valid.append(base)

    print(f"[CAMP] CSV parsed: {len(valid)} valid, {len(failed)} pre-failed")
    return valid, failed


# ── DB helpers ─────────────────────────────────────────────────────────────────
def create_campaign_doc(file_id: str, user_id: str, business_number: str,
                         valid: list, failed: list) -> str:
    db  = _get_db()
    doc = {
        "campaignFileId":  file_id,
        "userId":          user_id,
        "businessNumber":  business_number,
        "status":          "running",
        "progress_pct":    0,
        "total_contacts":  len(valid) + len(failed),
        "scheduled":       len(valid),
        "completed":       0,
        "failed":          len(failed),
        "in_progress":     0,
        "started_at":      _now_iso(),
        "ended_at":        None,
        "contacts":        valid + failed,
    }
    result = db[CAMPAIGNS_COL].insert_one(doc)
    cid    = str(result.inserted_id)
    width = 60
    label = f"CAMPAIGN STARTED — {cid[:16]}..."
    inner = f"  {label}  "
    side  = "═" * max(0, (width - len(inner)) // 2)
    print(f"\n╔{'═' * (width - 2)}╗\n║{side}{inner}{side}║\n╚{'═' * (width - 2)}╝")
    print(f"[CAMP] ID      : {cid}")
    print(f"[CAMP] Contacts: {len(valid)} valid, {len(failed)} pre-failed")
    print("─" * width)
    return cid


def update_contact(campaign_id: str, contact_id: str, fields: dict):
    """Atomically update one contact's fields inside the contacts array."""
    db         = _get_db()
    set_fields = {f"contacts.$.{k}": v for k, v in fields.items()}
    db[CAMPAIGNS_COL].update_one(
        {"_id": ObjectId(campaign_id), "contacts.contact_id": contact_id},
        {"$set": set_fields}
    )


def recalculate_counts(campaign_id: str):
    """Recount all contact statuses and update campaign-level fields."""
    db  = _get_db()
    doc = db[CAMPAIGNS_COL].find_one(
        {"_id": ObjectId(campaign_id)},
        {"contacts": 1, "total_contacts": 1}
    )
    if not doc:
        return

    contacts  = doc.get("contacts", [])
    total     = doc["total_contacts"]
    scheduled = sum(1 for c in contacts if c["status"] == "scheduled")
    in_prog   = sum(1 for c in contacts if c["status"] == "in_progress")
    completed = sum(1 for c in contacts if c["status"] == "completed")
    failed    = sum(1 for c in contacts if c["status"] == "failed")
    # progress = connected (completed) calls only, not failed attempts
    progress  = round((completed / total) * 100) if total > 0 else 0

    db[CAMPAIGNS_COL].update_one(
        {"_id": ObjectId(campaign_id)},
        {"$set": {
            "scheduled":    scheduled,
            "in_progress":  in_prog,
            "completed":    completed,
            "failed":       failed,
            "progress_pct": progress,
        }}
    )


# def finalize_campaign(campaign_id: str, campaign_file_id: str, stopped: bool = False):
#     """Mark campaign done and reset file status."""
#     db     = _get_db()
#     status = "stopped" if stopped else "completed"
#     db[CAMPAIGNS_COL].update_one(
#         {"_id": ObjectId(campaign_id)},
#         {"$set": {
#             "status":       status,
#             "ended_at":     _now_iso(),
#             "progress_pct": 100,
#         }}
#     )
#     # Reset file so it can be re-triggered
#     db[CAMPAIGN_FILES_COL].update_one(
#         {"_id": ObjectId(campaign_file_id)},
#         {"$set": {"campaignStatus": "inactive"}}
#     )
#     print(f"{'🛑 Stopped' if stopped else '✅ Completed'}: campaign {campaign_id}")


def finalize_campaign(campaign_id: str, campaign_file_id: str, stopped: bool = False):
    db     = _get_db()
    status = "stopped" if stopped else "completed"

    # If stopped — mark all remaining scheduled contacts as failed
    if stopped:
        db[CAMPAIGNS_COL].update_one(
            {"_id": ObjectId(campaign_id)},
            {"$set": {
                "contacts.$[elem].status":         "failed",
                "contacts.$[elem].failure_reason": "campaign_stopped",
            }},
            array_filters=[{"elem.status": {"$in": ["scheduled", "in_progress"]}}]
        )
        print(f"[CAMP] Marked remaining contacts failed (campaign_stopped)")

    db[CAMPAIGNS_COL].update_one(
        {"_id": ObjectId(campaign_id)},
        {"$set": {
            "status":       status,
            "ended_at":     _now_iso(),
            "progress_pct": 100,
            "scheduled":    0,
            "in_progress":  0,
        }}
    )
    db[CAMPAIGN_FILES_COL].update_one(
        {"_id": ObjectId(campaign_file_id)},
        {"$set": {"campaignStatus": "inactive"}}
    )
    width  = 60
    status_label = "STOPPED" if stopped else "COMPLETED"
    label  = f"CAMPAIGN {status_label} — {campaign_id[:20]}"
    inner  = f"  {label}  "
    pad    = "═" * max(0, (width - len(inner)) // 2)
    print(f"\n╔{'═' * (width - 2)}╗\n║{pad}{inner}{pad}║\n╚{'═' * (width - 2)}╝")
    print("─" * width)


def check_and_finalize(campaign_id: str, campaign_file_id: str):
    """
    Called after every contact status update.
    If no contacts are scheduled or in_progress → finalize.
    """
    db  = _get_db()
    doc = db[CAMPAIGNS_COL].find_one(
        {"_id": ObjectId(campaign_id)},
        {"contacts": 1, "status": 1}
    )
    if not doc or doc.get("status") in ("completed", "stopped"):
        return

    contacts   = doc.get("contacts", [])
    still_open = any(
        c["status"] in ("scheduled", "in_progress") for c in contacts
    )
    if not still_open:
        finalize_campaign(campaign_id, campaign_file_id)


# ── Outbound call + retry logic ────────────────────────────────────────────────
def _build_webhook_url(campaign_id: str, contact: dict,
                        user_id: str, business_number: str) -> str:
    from urllib.parse import quote
    ngrok = os.getenv("NGROK_URL", "").replace("wss://", "https://").replace("/media", "")
    name  = quote(f"{contact['first_name']} {contact['last_name']}".strip(), safe="")
    notes = quote(contact.get("agent_notes", ""), safe="")
    biz   = quote(business_number, safe="")
    return (
        f"{ngrok}/voice-outbound"
        f"?campaign_id={campaign_id}"
        f"&contact_id={contact['contact_id']}"
        f"&user_id={user_id}"
        f"&contact_name={name}"
        f"&call_purpose={contact.get('call_purpose', 'general')}"
        f"&language={contact.get('language', 'en')}"
        f"&agent_notes={notes}"
        f"&business_number={biz}"
    )


def _build_status_url(campaign_id: str, contact_id: str) -> str:
    ngrok = os.getenv("NGROK_URL", "").replace("wss://", "https://").replace("/media", "")
    return (
        f"{ngrok}/voice-outbound-status"
        f"?campaign_id={campaign_id}"
        f"&contact_id={contact_id}"
    )


async def _call_with_retry(contact: dict, business_number: str,
                            campaign_id: str, campaign_file_id: str,
                            user_id: str, stop_event: asyncio.Event):
    """
    Makes up to max_attempts calls for one contact.
    Retries on no-answer/busy/failed with delays: 0h → 2h → 4h.
    Updates outboundcampaigns contact after EACH attempt result.
    """
    max_att  = contact["max_attempts"]
    attempts = 0

    while attempts < max_att:
        if stop_event.is_set():
            update_contact(campaign_id, contact["contact_id"], {
                "status":         "failed",
                "failure_reason": "campaign_stopped",
            })
            recalculate_counts(campaign_id)
            return

        # Wait before retry (first attempt: no wait)
        if attempts > 0:
            delay = RETRY_DELAYS[min(attempts, len(RETRY_DELAYS) - 1)]
            print(f"[CAMP] Retry {attempts}/{max_att} for {contact['phone']} "
                  f"in {delay//3600}h")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=float(delay))
                # If we reach here, stop was triggered during wait
                update_contact(campaign_id, contact["contact_id"], {
                    "status":         "failed",
                    "failure_reason": "campaign_stopped",
                })
                recalculate_counts(campaign_id)
                return
            except asyncio.TimeoutError:
                pass   # delay elapsed — proceed with retry

        attempts += 1

        # Mark in_progress
        update_contact(campaign_id, contact["contact_id"], {
            "status":        "in_progress",
            "called_at":     _now_iso(),
            "attempts_made": attempts,
        })
        recalculate_counts(campaign_id)

        # Initiate Twilio call (sync SDK → run in thread)
        webhook_url = _build_webhook_url(
            campaign_id, contact, user_id, business_number
        )
        status_url = _build_status_url(campaign_id, contact["contact_id"])

        try:
            call = await asyncio.to_thread(
                _get_twilio().calls.create,
                **{
                    "to":                    contact["phone"],
                    "from_":                 business_number,
                    "url":                   webhook_url,
                    "method":                "POST",
                    "timeout":               CALL_TIMEOUT,
                    "status_callback":       status_url,
                    "status_callback_method": "POST",
                    "status_callback_event": [
                        "initiated", "ringing", "answered",
                        "completed", "failed", "busy", "no-answer"
                    ],
                }
            )
            print(f"[CAMP] Dialing {contact['first_name']} {contact['last_name']}"
                  f" ({contact['phone']})  attempt {attempts}/{max_att}"
                  f"  SID: {call.sid}")

            # Save call_sid so status callback can find it
            update_contact(campaign_id, contact["contact_id"], {
                "call_sid": call.sid
            })

            # ── Wait for status callback to mark completed/failed ──────────
            # Poll DB every 5s for up to 5 minutes
            max_wait = 300   # seconds
            waited   = 0
            while waited < max_wait:
                if stop_event.is_set():
                    break
                await asyncio.sleep(5)
                waited += 5

                db       = _get_db()
                doc      = db[CAMPAIGNS_COL].find_one(
                    {"_id": ObjectId(campaign_id),
                     "contacts.contact_id": contact["contact_id"]},
                    {"contacts.$": 1}
                )
                if doc:
                    current = doc["contacts"][0]
                    if current["status"] in ("completed", "failed"):
                        # Status callback already updated it
                        check_and_finalize(campaign_id, campaign_file_id)
                        return

            # Timeout — status callback never came, mark failed
            print(f"[CAMP] [WARN] No status callback for {contact['phone']} — marking failed")
            update_contact(campaign_id, contact["contact_id"], {
                "status":         "failed",
                "failure_reason": "status_callback_timeout",
            })
            recalculate_counts(campaign_id)

        except TwilioRestException as e:
            reason = {
                21211: "invalid_number",
                21214: "not_reachable",
                21215: "number_not_allowed",
                21216: "number_not_allowed",
                21217: "number_does_not_exist",
                13224: "call_timeout",
            }.get(e.code, f"twilio_error_{e.code}")

            print(f"[CAMP] [ERR]  Twilio {e.code} for {contact['phone']}: {reason}")

            
            # In _call_with_retry, update non_retryable set:
            non_retryable = {
                "invalid_number",
                "number_not_allowed",
                "number_does_not_exist",
                "twilio_error_21219",   # ← ADD: not a mobile number
                "twilio_error_21211",   # ← ADD: invalid number format
            }
            if reason in non_retryable:
                update_contact(campaign_id, contact["contact_id"], {
                    "status":         "failed",
                    "failure_reason": reason,
                })
                recalculate_counts(campaign_id)
                check_and_finalize(campaign_id, campaign_file_id)
                return

            # Retryable — loop continues for next attempt
            update_contact(campaign_id, contact["contact_id"], {
                "status":         "scheduled",   # reset for retry
                "failure_reason": f"attempt_{attempts}_failed: {reason}",
            })
            recalculate_counts(campaign_id)
            continue

    # All attempts exhausted
    print(f"[CAMP] All {max_att} attempt(s) exhausted for {contact['phone']}")
    update_contact(campaign_id, contact["contact_id"], {
        "status":         "failed",
        "failure_reason": f"all_{max_att}_attempts_exhausted",
    })
    recalculate_counts(campaign_id)
    check_and_finalize(campaign_id, campaign_file_id)


# ── Campaign runner ────────────────────────────────────────────────────────────
async def _run_campaign(campaign_id: str, campaign_file_id: str,
                         valid_contacts: list, business_number: str,
                         user_id: str, stop_event: asyncio.Event):
    """
    Groups contacts by scheduled_time.
    Each group runs concurrently (max MAX_CONCURRENT at once).
    Each contact uses _call_with_retry for max_attempts logic.
    """
    from itertools import groupby

    sorted_contacts = sorted(
        valid_contacts,
        key=lambda c: c.get("scheduled_ts") or 0
    )
    groups = [
        (ts, list(grp))
        for ts, grp in groupby(
            sorted_contacts, key=lambda c: c.get("scheduled_ts")
        )
    ]

    print(f"[CAMP] Running: {len(sorted_contacts)} contacts in {len(groups)} time group(s)")

    for ts, group in groups:
        if stop_event.is_set():
            break

        # Wait until scheduled time
        if ts:
            wait_secs = ts - time.time()
            if wait_secs > 0:
                print(f"[CAMP] Waiting {wait_secs:.0f}s for scheduled batch...")
                try:
                    await asyncio.wait_for(
                        stop_event.wait(), timeout=wait_secs
                    )
                    break   # stopped during wait
                except asyncio.TimeoutError:
                    pass

        # Process group in batches of MAX_CONCURRENT
        for i in range(0, len(group), MAX_CONCURRENT):
            if stop_event.is_set():
                break
            batch = group[i:i + MAX_CONCURRENT]
            await asyncio.gather(*[
                _call_with_retry(
                    c, business_number, campaign_id,
                    campaign_file_id, user_id, stop_event
                )
                for c in batch
            ])

    # Cleanup
    _active_campaigns.pop(campaign_id, None)

    if stop_event.is_set():
        finalize_campaign(campaign_id, campaign_file_id, stopped=True)
    else:
        check_and_finalize(campaign_id, campaign_file_id)


# ── Public API (called from FastAPI routes) ────────────────────────────────────
async def start_campaign(campaign_file_id: str, user_id: str) -> dict:
    """
    Called by POST /api/start-call-campaign from frontend.
    Returns campaign info dict.
    """
    db = _get_db()

    cf = db[CAMPAIGN_FILES_COL].find_one({"_id": ObjectId(campaign_file_id)})
    if not cf:
        raise ValueError(f"Campaign file {campaign_file_id} not found")

    if str(cf["userId"]) != user_id:
        raise ValueError("Campaign file does not belong to this user")

    user = db[USERS_COL].find_one(
        {"_id": cf["userId"]}, {"neoCallPhoneNumber": 1}
    )
    if not user or not user.get("neoCallPhoneNumber"):
        raise ValueError(f"No neoCallPhoneNumber for userId {user_id}")

    business_number = user["neoCallPhoneNumber"]

    # Parse + validate CSV
    valid, failed = fetch_and_validate_csv(cf["storageUrl"])

    # Create campaign document
    campaign_id = create_campaign_doc(
        campaign_file_id, user_id, business_number, valid, failed
    )

    # Update file status
    db[CAMPAIGN_FILES_COL].update_one(
        {"_id": cf["_id"]},
        {"$set": {"campaignStatus": "active"}}
    )

    # Launch campaign as asyncio task
    stop_event = asyncio.Event()
    _active_campaigns[campaign_id] = stop_event

    asyncio.create_task(
        _run_campaign(
            campaign_id, campaign_file_id,
            valid, business_number, user_id, stop_event
        )
    )

    return {
        "campaign_id":    campaign_id,
        "total_contacts": len(valid) + len(failed),
        "valid":          len(valid),
        "pre_failed":     len(failed),
        "status":         "running",
    }


async def stop_campaign(campaign_id: str) -> dict:
    """Called by POST /api/stop-call-campaign from frontend."""
    if campaign_id not in _active_campaigns:
        # Already done or doesn't exist
        return {"campaign_id": campaign_id, "status": "not_running"}

    _active_campaigns[campaign_id].set()
    return {"campaign_id": campaign_id, "status": "stopping"}


def handle_status_callback(campaign_id: str, contact_id: str,
                            call_status: str, call_sid: str,
                            stream_sid: str = None):
    """
    Called from /voice-outbound-status webhook (sync, runs in thread).
    Updates contact status based on Twilio's final call status.
    """
    if not campaign_id or not contact_id:
        return

    status_map = {
        "completed": "completed",
        "no-answer": "failed",
        "busy":      "failed",
        "failed":    "failed",
        "canceled":  "failed",
    }

    new_status = status_map.get(call_status)
    if not new_status:
        return   # in-progress, ringing etc — ignore

    failure_reason = None
    if new_status == "failed":
        failure_reason = call_status.replace("-", "_")

    fields = {
        "status":         new_status,
        "failure_reason": failure_reason,
    }
    if call_sid:
        fields["call_sid"] = call_sid
    if stream_sid:
        fields["stream_sid"] = stream_sid

    update_contact(campaign_id, contact_id, fields)
    recalculate_counts(campaign_id)
    print(f"[CAMP] Contact {contact_id} → {new_status}  SID: {call_sid}")


def start_campaign_poller(loop: asyncio.AbstractEventLoop):
    """
    No longer polls DB. Campaigns are triggered via API.
    We keep this for compatibility — it just stores the loop reference.
    """
    global _event_loop
    _event_loop = loop
    print("[ OK ]  CAMP | Campaign engine ready (API-triggered mode)")