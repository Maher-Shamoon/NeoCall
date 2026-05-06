# brain/outbound_campaign.py

import os
import io
import re
import csv
import time
import asyncio
import requests
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from bson import ObjectId
from pymongo import MongoClient
from twilio.rest import Client as TwilioClient
from twilio.base.exceptions import TwilioRestException

# ── Config ─────────────────────────────────────────────────────────────────────
MAX_CONCURRENT      = int(os.getenv("CAMPAIGN_MAX_CONCURRENT", "3"))  # set in .env
CALL_TIMEOUT        = 30     # seconds Twilio waits for pickup
RETRY_DELAYS        = [0, 2 * 3600, 4 * 3600]  # 0h, 2h, 4h between attempts
MAX_ATTEMPTS_CAP    = 3      # hard cap on max_attempts from CSV
DB_NAME             = "neocall"
CAMPAIGN_FILES_COL  = "outboundcampaignfiles"
CAMPAIGNS_COL       = "outboundcampaigns"
CAMPAIGN_HISTORY_COL = "outboundcampaignhistories"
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
# asyncio Tasks for each running _run_campaign coroutine — tracked so shutdown can cancel them
_campaign_tasks: dict[str, asyncio.Task]    = {}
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
    resp = requests.get(storage_url, timeout=15)
    resp.raise_for_status()
    raw_bytes = resp.content

    # Try encodings in order: UTF-8 with BOM → UTF-8 → Windows-1252 → Latin-1
    # Latin-1 never fails (every byte is valid) so it's the final fallback.
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            raw_text = raw_bytes.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    else:
        raw_text = raw_bytes.decode("latin-1")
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
            max_att = min(MAX_ATTEMPTS_CAP, max(1, int(float(row.get("max_attempts", "1")))))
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
                         storage_url: str, valid: list, failed: list) -> str:
    db    = _get_db()
    total = len(valid) + len(failed)
    # Pre-failed contacts count as already processed in progress
    initial_progress = round((len(failed) / total) * 100) if total > 0 else 0
    doc = {
        "campaignFileId":  file_id,
        "storageUrl":      storage_url,
        "userId":          user_id,
        "businessNumber":  business_number,
        "status":          "running",
        "progress_pct":    initial_progress,
        "total_contacts":  total,
        "scheduled":       len(valid),
        "rescheduled":     0,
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
    """
    Recount all contact statuses and push every live field to DB in one atomic write.
    Called after every contact state change so the frontend always sees current data.
    """
    db  = _get_db()
    doc = db[CAMPAIGNS_COL].find_one(
        {"_id": ObjectId(campaign_id)},
        {"contacts": 1, "total_contacts": 1}
    )
    if not doc:
        return

    contacts    = doc.get("contacts", [])
    total       = doc["total_contacts"]
    scheduled   = sum(1 for c in contacts if c["status"] == "scheduled")
    rescheduled = sum(1 for c in contacts if c["status"] == "rescheduled")
    in_prog     = sum(1 for c in contacts if c["status"] == "in_progress")
    completed   = sum(1 for c in contacts if c["status"] == "completed")
    failed      = sum(1 for c in contacts if c["status"] == "failed")

    # progress_pct = completed / total
    # Reaches 100 only when every contact is completed (none scheduled/rescheduled/in_progress/failed)
    if total > 0:
        raw = round((completed / total) * 100)
        all_done = (scheduled + rescheduled + in_prog + failed) == 0
        progress = 100 if (raw == 100 and all_done) else min(raw, 99)
    else:
        progress = 0

    db[CAMPAIGNS_COL].update_one(
        {"_id": ObjectId(campaign_id)},
        {"$set": {
            "scheduled":    scheduled,
            "rescheduled":  rescheduled,
            "in_progress":  in_prog,
            "completed":    completed,
            "failed":       failed,
            "progress_pct": progress,
        }}
    )


def finalize_campaign(campaign_id: str, campaign_file_id: str, stopped: bool = False):
    """
    Write terminal campaign status + ended_at in one DB write.
    recalculate_counts owns progress_pct — we never override it here.
    """
    db     = _get_db()
    status = "stopped" if stopped else "completed"

    db[CAMPAIGNS_COL].update_one(
        {"_id": ObjectId(campaign_id)},
        {"$set": {
            "status":      status,
            "ended_at":    _now_iso(),
            "in_progress": 0,       # guarantee no ghost in_progress on frontend
        }}
    )
    db[CAMPAIGN_FILES_COL].update_one(
        {"_id": ObjectId(campaign_file_id)},
        {"$set": {"campaignStatus": "inactive"}}
    )
    width        = 60
    status_label = "STOPPED" if stopped else "COMPLETED"
    label        = f"CAMPAIGN {status_label} — {campaign_id[:20]}"
    inner        = f"  {label}  "
    pad          = "═" * max(0, (width - len(inner)) // 2)
    print(f"\n╔{'═' * (width - 2)}╗\n║{pad}{inner}{pad}║\n╚{'═' * (width - 2)}╝")
    print("─" * width)


def check_and_finalize(campaign_id: str, campaign_file_id: str):
    """
    Called after every contact status update.
    If no contacts are scheduled, rescheduled, or in_progress → finalize.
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
        c["status"] in ("scheduled", "rescheduled", "in_progress")
        for c in contacts
    )
    if not still_open:
        finalize_campaign(campaign_id, campaign_file_id)


def _archive_campaign(campaign_id: str):
    """
    Move a campaign doc to outboundcampaignhistories.
    Any remaining open contacts (scheduled/rescheduled/in_progress) are marked
    failed with failure_reason="new_campaign_started".
    Preserves ended_at if already set (e.g. stopped campaigns).
    """
    db  = _get_db()
    try:
        campaign_oid = ObjectId(campaign_id)
    except Exception:
        return
    doc = db[CAMPAIGNS_COL].find_one({"_id": campaign_oid})
    if not doc:
        return

    now = _now_iso()
    contacts = doc.get("contacts", [])
    for c in contacts:
        if c["status"] in ("scheduled", "rescheduled", "in_progress"):
            c["status"]         = "failed"
            c["failure_reason"] = "new_campaign_started"

    doc["contacts"]    = contacts
    doc["status"]      = doc.get("status") if doc.get("status") in ("stopped", "completed") else "stopped"
    doc["ended_at"]    = doc.get("ended_at") or now
    doc["archived_at"] = now

    db[CAMPAIGN_HISTORY_COL].insert_one(doc)
    db[CAMPAIGNS_COL].delete_one({"_id": campaign_oid})
    print(f"[CAMP] Archived campaign {campaign_id} → outboundcampaignhistories")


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
    Contact status lifecycle: scheduled → in_progress → completed | rescheduled | failed

    All PyMongo calls run in asyncio.to_thread so the event loop stays free
    for other concurrent contact tasks while DB I/O is in progress.
    """
    # Async wrappers so DB calls never block the event loop
    async def _upd(fields: dict):
        await asyncio.to_thread(update_contact, campaign_id, contact["contact_id"], fields)

    async def _recalc():
        await asyncio.to_thread(recalculate_counts, campaign_id)

    async def _finalize():
        await asyncio.to_thread(check_and_finalize, campaign_id, campaign_file_id)

    async def _poll_status() -> str:
        """Read current contact status from DB without blocking the loop."""
        def _read():
            db  = _get_db()
            doc = db[CAMPAIGNS_COL].find_one(
                {"_id": ObjectId(campaign_id),
                 "contacts.contact_id": contact["contact_id"]},
                {"contacts.$": 1}
            )
            if doc and doc.get("contacts"):
                return doc["contacts"][0].get("status", "")
            return ""
        return await asyncio.to_thread(_read)

    max_att  = contact["max_attempts"]
    attempts = 0

    while attempts < max_att:
        # ── Check stop before starting this attempt ────────────────────────
        if stop_event.is_set():
            await _recalc()
            return

        # ── Wait before retry (first attempt: no wait) ─────────────────────
        if attempts > 0:
            delay = RETRY_DELAYS[min(attempts, len(RETRY_DELAYS) - 1)]
            print(f"[CAMP] Retry {attempts}/{max_att} for {contact['phone']} "
                  f"in {delay//3600}h")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=float(delay))
                await _recalc()
                return
            except asyncio.TimeoutError:
                pass

            if stop_event.is_set():
                await _recalc()
                return

        attempts += 1

        # ── Mark in_progress ───────────────────────────────────────────────
        await _upd({"status": "in_progress", "called_at": _now_iso(), "attempts_made": attempts})
        await _recalc()

        # ── Initiate Twilio call ───────────────────────────────────────────
        webhook_url = _build_webhook_url(campaign_id, contact, user_id, business_number)
        status_url  = _build_status_url(campaign_id, contact["contact_id"])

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

            await _upd({"call_sid": call.sid})

            # ── Poll for terminal status (non-blocking) ────────────────────
            TERMINAL = {"completed", "no_answer", "busy", "canceled", "failed"}
            max_wait = 200   # was 120 — covers calls up to ~3 min before falling back
            waited   = 0
            terminal_status = ""

            while waited < max_wait:
                if stop_event.is_set():
                    if attempts < max_att:
                        await _upd({"status": "rescheduled",
                                    "failure_reason": f"attempt_{attempts}_stopped"})
                    await _recalc()
                    return

                await asyncio.sleep(3)   # reduced from 5s — catches callbacks faster
                waited += 3

                status = await _poll_status()
                if status in TERMINAL:
                    terminal_status = status
                    break
            else:
                print(f"[CAMP] [WARN] No status callback for {contact['phone']} "
                      f"(attempt {attempts}/{max_att}) — treating as no-answer")

            if terminal_status == "completed":
                await _upd({"status": "completed", "failure_reason": None})
                await _finalize()
                return

            # ── Not completed — decide retry or final fail ─────────────────
            if attempts < max_att:
                await _upd({"status": "rescheduled",
                            "failure_reason": f"attempt_{attempts}_no_answer"})
                await _recalc()
            else:
                await _upd({"status": "failed",
                            "failure_reason": f"all_{max_att}_attempts_no_answer"})
                await _recalc()
                await _finalize()
                return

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

            non_retryable = {
                "invalid_number", "number_not_allowed",
                "number_does_not_exist", "twilio_error_21219", "twilio_error_21211",
            }
            if reason in non_retryable:
                await _upd({"status": "failed", "failure_reason": reason})
                await _recalc()
                await _finalize()
                return

            if attempts < max_att:
                await _upd({"status": "rescheduled",
                            "failure_reason": f"attempt_{attempts}_failed: {reason}"})
            else:
                await _upd({"status": "failed",
                            "failure_reason": f"attempt_{attempts}_failed: {reason}"})
                await _recalc()
                await _finalize()
                return
            await _recalc()
            continue

    # All attempts exhausted
    print(f"[CAMP] All {max_att} attempt(s) exhausted for {contact['phone']}")
    await _upd({"status": "failed", "failure_reason": f"all_{max_att}_attempts_exhausted"})
    await _recalc()
    await _finalize()


# ── Campaign runner ────────────────────────────────────────────────────────────
async def _run_campaign(campaign_id: str, campaign_file_id: str,
                         valid_contacts: list, business_number: str,
                         user_id: str, stop_event: asyncio.Event):
    """
    Each contact runs as an independent asyncio task (true concurrency, max MAX_CONCURRENT
    at a time via a semaphore). Contacts whose scheduled_ts is in the past fire immediately.
    Contacts scheduled in the future wait until their time, independently of other contacts.
    """
    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def _run_one(contact: dict):
        # Wait until scheduled time if it's in the future
        ts = contact.get("scheduled_ts")
        if ts:
            wait_secs = ts - time.time()
            if wait_secs > 0:
                print(f"[CAMP] Contact {contact['contact_id']} ({contact['first_name']}) "
                      f"scheduled in {wait_secs:.0f}s")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=wait_secs)
                    return   # stop fired during wait — leave status as-is
                except asyncio.TimeoutError:
                    pass   # time reached — proceed

        if stop_event.is_set():
            return

        async with sem:
            await _call_with_retry(
                contact, business_number, campaign_id,
                campaign_file_id, user_id, stop_event
            )

    print(f"[CAMP] Running: {len(valid_contacts)} contact(s) concurrently "
          f"(max {MAX_CONCURRENT} at once)")

    # Launch all contacts as independent tasks — they self-schedule
    tasks = [asyncio.create_task(_run_one(c)) for c in valid_contacts]
    await asyncio.gather(*tasks, return_exceptions=True)

    _active_campaigns.pop(campaign_id, None)

    if stop_event.is_set():
        await asyncio.to_thread(finalize_campaign, campaign_id, campaign_file_id, True)
    else:
        await asyncio.to_thread(check_and_finalize, campaign_id, campaign_file_id)


# ── Public API (called from FastAPI routes) ────────────────────────────────────
async def start_campaign(campaign_file_id: str, user_id: str) -> dict:
    """
    One document per user in outboundcampaigns at all times.

    Decision tree:
      1. Load campaign file + user + ALL existing docs for this userId.
      2. Find the doc that matches this campaignFileId (same CSV):
         - status=running  → return early (already running)
         - status=stopped  → resume (update in-place, re-run remaining contacts)
         - status=completed → archive it, start fresh from same CSV
      3. All OTHER docs for this userId (different campaignFileId) → archive them.
         If any are running, signal their stop_event first.
      4. Create new campaign doc and launch runner.
    """

    def _load_prereqs():
        db = _get_db()
        try:
            file_oid = ObjectId(campaign_file_id)
        except Exception:
            raise ValueError(f"Invalid campaignFileId: {campaign_file_id}")

        cf = db[CAMPAIGN_FILES_COL].find_one({"_id": file_oid})
        if not cf:
            raise ValueError(f"Campaign file {campaign_file_id} not found")

        if str(cf.get("userId", "")) != str(user_id):
            raise ValueError("Campaign file does not belong to this user")

        user = db[USERS_COL].find_one({"_id": cf["userId"]}, {"neoCallPhoneNumber": 1})
        if not user or not user.get("neoCallPhoneNumber"):
            raise ValueError(f"No neoCallPhoneNumber for userId {user_id}")

        # Load ALL campaign docs for this user — we enforce single-doc invariant here
        all_docs = list(db[CAMPAIGNS_COL].find({"userId": user_id}))
        return cf, user["neoCallPhoneNumber"], cf["storageUrl"], all_docs

    cf, business_number, storage_url, all_docs = await asyncio.to_thread(_load_prereqs)

    # Split docs: the one matching this campaignFileId vs all others
    matching = [d for d in all_docs if str(d.get("campaignFileId", "")) == campaign_file_id]
    others   = [d for d in all_docs if str(d.get("campaignFileId", "")) != campaign_file_id]

    # ── Stop + archive all docs for other campaign files ──────────────────
    for doc in others:
        old_id = str(doc["_id"])
        # If it's running in memory, signal stop first
        if old_id in _active_campaigns:
            _active_campaigns[old_id].set()
            print(f"[CAMP] Stopping running campaign {old_id} — user switched to new CSV")
        await asyncio.to_thread(_archive_campaign, old_id)

    # ── Handle the matching doc (same campaignFileId) ─────────────────────
    existing = matching[0] if matching else None

    if existing:
        existing_id     = str(existing["_id"])
        existing_status = existing.get("status")
        existing_url    = existing.get("storageUrl", "")

        if existing_status == "running":
            # Already running this exact campaign — don't restart
            return {
                "campaign_id":    existing_id,
                "total_contacts": existing.get("total_contacts", 0),
                "status":         "running",
                "message":        "Campaign already running",
            }

        if existing_url != storage_url:
            # Same campaignFileId but URL changed (file was re-uploaded) → archive
            print(f"[CAMP] CSV re-uploaded — archiving campaign {existing_id}")
            await asyncio.to_thread(_archive_campaign, existing_id)
            # Fall through to create new

        elif existing_status == "stopped":
            # Resume: same CSV, previously stopped
            print(f"[CAMP] Resuming stopped campaign {existing_id}")
            campaign_id = existing_id

            contacts_to_run = [
                c for c in existing.get("contacts", [])
                if c["status"] in ("scheduled", "rescheduled")
            ]

            if not contacts_to_run:
                return {
                    "campaign_id":    campaign_id,
                    "total_contacts": existing.get("total_contacts", 0),
                    "status":         "completed",
                    "message":        "No contacts left to call",
                }

            def _resume_update():
                db = _get_db()
                db[CAMPAIGNS_COL].update_one(
                    {"_id": ObjectId(campaign_id)},
                    {"$set": {"status": "running", "ended_at": None}}
                )
                db[CAMPAIGN_FILES_COL].update_one(
                    {"_id": cf["_id"]},
                    {"$set": {"campaignStatus": "active"}}
                )
            await asyncio.to_thread(_resume_update)

            stop_event = asyncio.Event()
            _active_campaigns[campaign_id] = stop_event
            task = asyncio.create_task(
                _run_campaign(campaign_id, campaign_file_id,
                              contacts_to_run, business_number, user_id, stop_event)
            )
            _campaign_tasks[campaign_id] = task
            task.add_done_callback(lambda _: _campaign_tasks.pop(campaign_id, None))

            return {
                "campaign_id":    campaign_id,
                "total_contacts": existing.get("total_contacts", 0),
                "resuming":       len(contacts_to_run),
                "status":         "running",
                "message":        f"Campaign resumed with {len(contacts_to_run)} contact(s)",
            }

        else:
            # Same CSV, completed — archive it and start fresh
            print(f"[CAMP] Re-starting completed campaign {existing_id} — archiving first")
            await asyncio.to_thread(_archive_campaign, existing_id)
            # Fall through to create new

    # ── Create new campaign doc ────────────────────────────────────────────
    valid, failed = await asyncio.to_thread(fetch_and_validate_csv, storage_url)

    def _create_and_activate():
        cid = create_campaign_doc(
            campaign_file_id, user_id, business_number, storage_url, valid, failed
        )
        db = _get_db()
        db[CAMPAIGN_FILES_COL].update_one(
            {"_id": cf["_id"]},
            {"$set": {"campaignStatus": "active"}}
        )
        return cid

    campaign_id = await asyncio.to_thread(_create_and_activate)

    stop_event = asyncio.Event()
    _active_campaigns[campaign_id] = stop_event
    task = asyncio.create_task(
        _run_campaign(campaign_id, campaign_file_id,
                      valid, business_number, user_id, stop_event)
    )
    _campaign_tasks[campaign_id] = task
    task.add_done_callback(lambda _: _campaign_tasks.pop(campaign_id, None))

    return {
        "campaign_id":    campaign_id,
        "total_contacts": len(valid) + len(failed),
        "valid":          len(valid),
        "pre_failed":     len(failed),
        "status":         "running",
    }


async def stop_campaign(campaign_id: str) -> dict:
    """
    Called by POST /api/stop-call-campaign from frontend.
    Immediately updates DB status to stopped + marks any in_progress as rescheduled.
    """
    try:
        campaign_oid = ObjectId(campaign_id)
    except Exception:
        raise ValueError(f"Invalid campaignId: {campaign_id}")

    def _do_stop():
        db = _get_db()
        db[CAMPAIGNS_COL].update_one(
            {"_id": campaign_oid, "status": "running"},
            {"$set": {"status": "stopped", "ended_at": _now_iso()}}
        )
        db[CAMPAIGNS_COL].update_one(
            {"_id": campaign_oid},
            {"$set": {
                "contacts.$[elem].status":         "rescheduled",
                "contacts.$[elem].failure_reason": "campaign_stopped_mid_call",
            }},
            array_filters=[{"elem.status": "in_progress"}]
        )
        recalculate_counts(campaign_id)

    await asyncio.to_thread(_do_stop)

    # Signal the async runner to stop
    if campaign_id in _active_campaigns:
        _active_campaigns[campaign_id].set()

    return {"campaign_id": campaign_id, "status": "stopped"}


def _get_campaign_file_id(campaign_id: str) -> str:
    """Look up campaignFileId for a given campaign _id."""
    try:
        db  = _get_db()
        doc = db[CAMPAIGNS_COL].find_one(
            {"_id": ObjectId(campaign_id)}, {"campaignFileId": 1}
        )
        return str(doc["campaignFileId"]) if doc else ""
    except Exception:
        return ""


def handle_status_callback(campaign_id: str, contact_id: str,
                            call_status: str, call_sid: str,
                            stream_sid: str = None):
    """
    Called from /voice-outbound-status webhook (sync, runs in thread).
    Writes terminal call statuses so the poll loop in _call_with_retry can exit
    immediately rather than waiting for the full timeout.

    Terminal statuses handled:
      completed → contact picked up and call finished
      no-answer / busy / canceled → contact did not pick up
      failed → Twilio-level failure (network/number error)

    NOTE: we only signal the poll loop here. Retry/finalize decisions are made
    exclusively inside _call_with_retry — never here.
    """
    if not campaign_id or not contact_id:
        return

    # Map Twilio status → our internal status (underscores, not hyphens)
    status_map = {
        "completed": "completed",
        "no-answer": "no_answer",
        "busy":      "busy",
        "canceled":  "canceled",
        "failed":    "failed",
    }
    internal_status = status_map.get(call_status)
    if not internal_status:
        return   # initiated / ringing / in-progress — not terminal, ignore

    # Only update if the contact is currently in_progress for this call_sid.
    # Prevents late Twilio callbacks from overwriting rescheduled/failed status
    # that _call_with_retry already set after the poll loop exited.
    db  = _get_db()
    doc = db[CAMPAIGNS_COL].find_one(
        {"_id": ObjectId(campaign_id), "contacts.contact_id": contact_id},
        {"contacts.$": 1}
    )
    if not doc or not doc.get("contacts"):
        return

    current        = doc["contacts"][0]
    current_status = current.get("status")

    # Normal path: contact is in_progress — accept any terminal status.
    # Special path: contact is rescheduled BUT the call_sid matches AND
    # Twilio says "completed" — the poll loop timed out while the call was
    # still running (calls longer than max_wait seconds hit this).
    # In that case we must override rescheduled → completed so the call is
    # not counted as a failed attempt and retried unnecessarily.
    same_sid    = current.get("call_sid") == call_sid
    overridable = (current_status == "rescheduled" and
                   internal_status == "completed" and
                   same_sid)

    if current_status != "in_progress" and not overridable:
        print(f"[CAMP] Status callback ignored (contact {contact_id} is "
              f"'{current_status}', not in_progress) — SID: {call_sid}")
        return

    if overridable:
        print(f"[CAMP] Overriding rescheduled → completed for contact {contact_id} "
              f"(call lasted longer than poll window) — SID: {call_sid}")

    fields = {"status": internal_status}
    if internal_status == "completed":
        fields["failure_reason"] = None   # clear any prior failure_reason from earlier attempts
    if call_sid:
        fields["call_sid"] = call_sid
    if stream_sid:
        fields["stream_sid"] = stream_sid

    update_contact(campaign_id, contact_id, fields)
    recalculate_counts(campaign_id)
    print(f"[CAMP] Status callback: contact {contact_id} → {internal_status}  SID: {call_sid}")

    # After writing completed status, check if all contacts are now terminal.
    # This catches the case where _call_with_retry is still in a retry-wait loop
    # but all contacts have actually finished — finalize immediately.
    if internal_status == "completed":
        check_and_finalize(campaign_id, _get_campaign_file_id(campaign_id))


async def shutdown_all_campaigns():
    """
    Called from lifespan shutdown (Ctrl+C / server stop).
    Signals all running campaigns to stop, then cancels their asyncio Tasks
    so the event loop can exit cleanly without hanging.
    """
    if not _active_campaigns and not _campaign_tasks:
        return

    count = len(_active_campaigns)
    print(f"[STOP]  CAMP | Stopping {count} running campaign(s)...")

    # Signal all stop_events so _call_with_retry exits its loops quickly
    for ev in list(_active_campaigns.values()):
        ev.set()

    # Cancel all tasks and wait briefly for them to finish
    tasks = list(_campaign_tasks.values())
    if tasks:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    _active_campaigns.clear()
    _campaign_tasks.clear()
    print(f"[STOP]  CAMP | All campaigns stopped")


def start_campaign_poller(loop: asyncio.AbstractEventLoop):
    """
    No longer polls DB. Campaigns are triggered via API.
    We keep this for compatibility — it just stores the loop reference.
    """
    global _event_loop
    _event_loop = loop
    print("[ OK ]  CAMP | Campaign engine ready (API-triggered mode)")
