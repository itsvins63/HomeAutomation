#!/usr/bin/env python3
"""home-monitor.py — Phase 6: Capture + Analyze + Log + Discord + Alerts + Reports + Video

Captures snapshots and video clips from the Tapo C110 camera via RTSP,
sends to Codex Vision for structured analysis,
logs events to JSONL, provides a Discord bot interface,
auto-monitors with rule-based alerts, sends scheduled reports,
and supports video clip capture with multi-frame analysis.

Usage:
  python home-monitor.py              # single snapshot
  python home-monitor.py --loop 300   # every 5 minutes (CLI only)
  python home-monitor.py --history    # print today's events
  python home-monitor.py --discord    # start Discord bot

Discord commands:
  !snap                  — capture + analyze snapshot
  !clip [secs]           — record clip (default 30s), extract keyframes, analyze
  !summary               — today's event timeline
  !status                — system health
  !monitor start [secs]  — start auto-capture snapshots (default 300s)
  !monitor video [secs]  — start auto-capture clips (default 300s interval, 30s clips)
  !monitor stop          — stop auto-capture
  !alerts                — show today's alerts
  !report                — generate today's daily report now
  !report weekly         — generate this week's report now
  !schedule on/off       — enable/disable auto daily 8 PM report

Run: uv run --with requests --with python-dotenv --with discord.py python home-monitor.py --discord
"""
import json
import os
import sys
import base64
import subprocess
import datetime
import time
import argparse
import asyncio
import glob as glob_mod
from dotenv import load_dotenv
import requests as req

load_dotenv()

# ─── Config ─────────────────────────────────────────────────────────
RTSP_URL = "rtsp://supvini12%40gmail.com:supvini12%40Tapo@192.168.1.16:554/stream1"
WORKSPACE = os.path.expanduser("~/.mini-openclaw")
SNAPSHOT_DIR = os.path.join(WORKSPACE, "snapshots")
EVENT_LOG_DIR = os.path.join(WORKSPACE, "events")
ALERT_LOG_DIR = os.path.join(WORKSPACE, "alerts")
CLIP_DIR = os.path.join(WORKSPACE, "clips")
KEYFRAME_DIR = os.path.join(WORKSPACE, "keyframes")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(EVENT_LOG_DIR, exist_ok=True)
os.makedirs(ALERT_LOG_DIR, exist_ok=True)
os.makedirs(CLIP_DIR, exist_ok=True)
os.makedirs(KEYFRAME_DIR, exist_ok=True)

OPENAI_AUTH_TOKEN = os.getenv("OPENAI_AUTH_TOKEN")

# ─── Codex helpers ──────────────────────────────────────────────────

def decode_jwt_payload(token):
    parts = token.split(".")
    payload = parts[1]
    payload += "=" * (4 - len(payload) % 4)
    return json.loads(base64.urlsafe_b64decode(payload))


def extract_account_id(token):
    return decode_jwt_payload(token).get(
        "https://api.openai.com/auth", {}
    ).get("chatgpt_account_id")


def call_codex_vision(image_b64, prompt):
    """Send an image + text prompt to Codex Responses API (vision)."""
    account_id = extract_account_id(OPENAI_AUTH_TOKEN)
    headers = {
        "Authorization": f"Bearer {OPENAI_AUTH_TOKEN}",
        "chatgpt-account-id": account_id,
        "OpenAI-Beta": "responses=experimental",
        "originator": "pi",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    body = {
        "model": "gpt-5.3-codex",
        "store": False,
        "stream": True,
        "instructions": ANALYSIS_SOUL,
        "input": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",
                        "image_url": f"data:image/jpeg;base64,{image_b64}",
                    },
                    {
                        "type": "input_text",
                        "text": prompt,
                    },
                ],
            },
        ],
    }
    resp = req.post(
        "https://chatgpt.com/backend-api/codex/responses",
        headers=headers,
        json=body,
        stream=True,
        timeout=120,
    )
    if not resp.ok:
        return f"Codex error {resp.status_code}: {resp.text[:300]}"

    text_parts = []
    for raw_line in resp.iter_lines():
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        etype = event.get("type", "")
        if etype == "response.output_text.delta":
            text_parts.append(event.get("delta", ""))
        elif etype == "error":
            return f"Codex error: {event.get('message', str(event))}"
        elif etype == "response.failed":
            msg = event.get("response", {}).get("error", {}).get("message", "unknown")
            return f"Codex failed: {msg}"
    return "".join(text_parts) or "(no response)"


def call_codex_vision_multi(images_b64, prompt):
    """Send multiple images + text prompt to Codex Responses API (multi-frame vision)."""
    account_id = extract_account_id(OPENAI_AUTH_TOKEN)
    headers = {
        "Authorization": f"Bearer {OPENAI_AUTH_TOKEN}",
        "chatgpt-account-id": account_id,
        "OpenAI-Beta": "responses=experimental",
        "originator": "pi",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    # Build content array: one input_image per frame, then the text prompt
    content = []
    for i, img_b64 in enumerate(images_b64):
        content.append({
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{img_b64}",
        })
    content.append({
        "type": "input_text",
        "text": prompt,
    })
    body = {
        "model": "gpt-5.3-codex",
        "store": False,
        "stream": True,
        "instructions": ANALYSIS_SOUL,
        "input": [
            {
                "role": "user",
                "content": content,
            },
        ],
    }
    resp = req.post(
        "https://chatgpt.com/backend-api/codex/responses",
        headers=headers,
        json=body,
        stream=True,
        timeout=180,
    )
    if not resp.ok:
        return f"Codex error {resp.status_code}: {resp.text[:300]}"

    text_parts = []
    for raw_line in resp.iter_lines():
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        etype = event.get("type", "")
        if etype == "response.output_text.delta":
            text_parts.append(event.get("delta", ""))
        elif etype == "error":
            return f"Codex error: {event.get('message', str(event))}"
        elif etype == "response.failed":
            msg = event.get("response", {}).get("error", {}).get("message", "unknown")
            return f"Codex failed: {msg}"
    return "".join(text_parts) or "(no response)"


def call_codex_text(prompt, instructions="You are a helpful home monitoring assistant."):
    """Call Codex Responses API with text only (no image). For generating reports."""
    account_id = extract_account_id(OPENAI_AUTH_TOKEN)
    headers = {
        "Authorization": f"Bearer {OPENAI_AUTH_TOKEN}",
        "chatgpt-account-id": account_id,
        "OpenAI-Beta": "responses=experimental",
        "originator": "pi",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    body = {
        "model": "gpt-5.3-codex",
        "store": False,
        "stream": True,
        "instructions": instructions,
        "input": [{"role": "user", "content": prompt}],
    }
    resp = req.post(
        "https://chatgpt.com/backend-api/codex/responses",
        headers=headers,
        json=body,
        stream=True,
        timeout=120,
    )
    if not resp.ok:
        return f"Codex error {resp.status_code}: {resp.text[:300]}"

    text_parts = []
    for raw_line in resp.iter_lines():
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        etype = event.get("type", "")
        if etype == "response.output_text.delta":
            text_parts.append(event.get("delta", ""))
    return "".join(text_parts) or "(no response)"


# ─── Analysis prompts ──────────────────────────────────────────────

ANALYSIS_SOUL = """You are a home monitoring AI assistant for a family in Bangalore.

Family members:
- Father (Vinayak) — works from home
- Mother (Supreetha) — works from home
- Son (older kid, ~4 years)
- Daughter (younger kid, ~1 year)
- Caretaker — helps with kids and household
- Cook — prepares meals

Your job: analyze camera snapshots and return a structured JSON report.
Always respond with valid JSON only, no markdown fences, no extra text."""

ANALYSIS_PROMPT = """Analyze this home camera snapshot. Return JSON with these fields:

{
  "timestamp": "<from the camera overlay or estimate>",
  "room": "<which room this appears to be>",
  "people_count": <number>,
  "people": [
    {
      "label": "<adult_female / adult_male / child / toddler / unknown>",
      "activity": "<what they are doing>",
      "location_in_frame": "<left / center / right / background>"
    }
  ],
  "safety_concerns": ["<list any concerns, or empty>"],
  "notable_observations": ["<anything interesting>"],
  "overall_summary": "<one sentence summary of the scene>"
}"""

VIDEO_ANALYSIS_PROMPT = """These are {frame_count} keyframes extracted from a {duration}-second video clip, taken {interval} seconds apart in chronological order.

Analyze the sequence of frames to understand what happened during this clip. Return JSON with these fields:

{{
  "duration_seconds": {duration},
  "room": "<which room>",
  "people_count": <max people seen across frames>,
  "people": [
    {{
      "label": "<adult_female / adult_male / child / toddler / unknown>",
      "activity": "<what they were doing across the clip>",
      "movement": "<stationary / moving / entered / exited / not visible in all frames>"
    }}
  ],
  "activity_summary": "<2-3 sentence description of what happened during the clip>",
  "movement_detected": <true/false>,
  "safety_concerns": ["<list any concerns, or empty>"],
  "notable_observations": ["<anything interesting>"],
  "scene_changes": ["<describe any changes between frames>"]
}}"""

# ─── Capture ────────────────────────────────────────────────────────

def capture_snapshot():
    """Capture a single JPEG frame from the camera via ffmpeg."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(SNAPSHOT_DIR, f"snap_{ts}.jpg")

    cmd = [
        "ffmpeg", "-y",
        "-rtsp_transport", "tcp",
        "-i", RTSP_URL,
        "-frames:v", "1",
        "-q:v", "5",
        filepath,
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=15
    )
    if result.returncode != 0:
        print(f"ffmpeg error: {result.stderr[-300:]}", file=sys.stderr)
        return None
    size = os.path.getsize(filepath)
    print(f"Captured: {filepath} ({size:,} bytes)")
    return filepath


def capture_clip(duration=30):
    """Record a video clip from the camera via ffmpeg. Returns clip path or None."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(CLIP_DIR, f"clip_{ts}.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-rtsp_transport", "tcp",
        "-i", RTSP_URL,
        "-t", str(duration),
        "-an",              # drop audio (pcm_alaw not supported in mp4)
        "-c:v", "copy",     # copy video stream as-is (no re-encoding)
        filepath,
    ]
    print(f"Recording {duration}s clip...")
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=duration + 30
    )
    if result.returncode != 0:
        print(f"ffmpeg clip error: {result.stderr[-300:]}", file=sys.stderr)
        return None
    size = os.path.getsize(filepath)
    print(f"Recorded: {filepath} ({size:,} bytes)")
    return filepath


def extract_keyframes(clip_path, interval=5):
    """Extract keyframes from a clip at the given interval. Returns list of JPEG paths."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_pattern = os.path.join(KEYFRAME_DIR, f"kf_{ts}_%03d.jpg")

    cmd = [
        "ffmpeg", "-y",
        "-i", clip_path,
        "-vf", f"fps=1/{interval}",
        "-q:v", "5",
        output_pattern,
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=60
    )
    if result.returncode != 0:
        print(f"ffmpeg keyframe error: {result.stderr[-300:]}", file=sys.stderr)
        return []

    # Collect the extracted frames (sorted)
    prefix = f"kf_{ts}_"
    frames = sorted([
        os.path.join(KEYFRAME_DIR, f)
        for f in os.listdir(KEYFRAME_DIR)
        if f.startswith(prefix) and f.endswith(".jpg")
    ])
    print(f"Extracted {len(frames)} keyframes (every {interval}s)")
    return frames


def cleanup_old_clips(max_age_days=7):
    """Delete clips and keyframes older than max_age_days."""
    cutoff = time.time() - (max_age_days * 86400)
    deleted = 0
    for directory in [CLIP_DIR, KEYFRAME_DIR]:
        for f in os.listdir(directory):
            fpath = os.path.join(directory, f)
            if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                os.remove(fpath)
                deleted += 1
    if deleted:
        print(f"Cleaned up {deleted} old clip/keyframe files (>{max_age_days} days)")
    return deleted


# ─── Event Log ──────────────────────────────────────────────────────

def today_log_path():
    """Return path to today's JSONL event log."""
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    return os.path.join(EVENT_LOG_DIR, f"{date_str}.jsonl")


def today_alert_path():
    """Return path to today's JSONL alert log."""
    date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    return os.path.join(ALERT_LOG_DIR, f"{date_str}.jsonl")


def log_event(snapshot_path, analysis_raw, event_type="snapshot"):
    """Parse analysis and append to today's JSONL log. Returns the event dict."""
    now = datetime.datetime.now()
    event = {
        "captured_at": now.isoformat(),
        "type": event_type,
        "snapshot": snapshot_path,
    }
    try:
        parsed = json.loads(analysis_raw)
        event["analysis"] = parsed
        event["status"] = "ok"
    except json.JSONDecodeError:
        event["analysis_raw"] = analysis_raw
        event["status"] = "parse_error"

    log_path = today_log_path()
    with open(log_path, "a") as f:
        f.write(json.dumps(event) + "\n")

    return event


def log_video_event(clip_path, keyframe_paths, analysis_raw, duration):
    """Log a video analysis event to today's JSONL log. Returns the event dict."""
    now = datetime.datetime.now()
    event = {
        "captured_at": now.isoformat(),
        "type": "video",
        "clip": clip_path,
        "keyframes": keyframe_paths,
        "duration_seconds": duration,
        "snapshot": keyframe_paths[0] if keyframe_paths else None,  # first frame as thumbnail
    }
    try:
        parsed = json.loads(analysis_raw)
        event["analysis"] = parsed
        event["status"] = "ok"
    except json.JSONDecodeError:
        event["analysis_raw"] = analysis_raw
        event["status"] = "parse_error"

    log_path = today_log_path()
    with open(log_path, "a") as f:
        f.write(json.dumps(event) + "\n")

    return event


def log_alert(alert):
    """Append an alert to today's alert log."""
    alert_path = today_alert_path()
    with open(alert_path, "a") as f:
        f.write(json.dumps(alert) + "\n")


def read_events(n=None):
    """Read events from today's log. If n is set, return last n events."""
    log_path = today_log_path()
    if not os.path.exists(log_path):
        return []
    events = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    if n:
        events = events[-n:]
    return events


def read_alerts(n=None):
    """Read alerts from today's alert log."""
    alert_path = today_alert_path()
    if not os.path.exists(alert_path):
        return []
    alerts = []
    with open(alert_path) as f:
        for line in f:
            line = line.strip()
            if line:
                alerts.append(json.loads(line))
    if n:
        alerts = alerts[-n:]
    return alerts


# ─── Reports ───────────────────────────────────────────────────────

def read_events_for_date(date_str):
    """Read events for a specific date (YYYY-MM-DD)."""
    log_path = os.path.join(EVENT_LOG_DIR, f"{date_str}.jsonl")
    if not os.path.exists(log_path):
        return []
    events = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def read_alerts_for_date(date_str):
    """Read alerts for a specific date (YYYY-MM-DD)."""
    alert_path = os.path.join(ALERT_LOG_DIR, f"{date_str}.jsonl")
    if not os.path.exists(alert_path):
        return []
    alerts = []
    with open(alert_path) as f:
        for line in f:
            line = line.strip()
            if line:
                alerts.append(json.loads(line))
    return alerts


def build_daily_data(date_str=None):
    """Build a data summary for a given date for the LLM to narrate."""
    if not date_str:
        date_str = datetime.datetime.now().strftime("%Y-%m-%d")
    events = read_events_for_date(date_str)
    alerts = read_alerts_for_date(date_str)

    if not events:
        return None, f"No events recorded on {date_str}."

    # Build compact timeline
    timeline = []
    for e in events:
        if e["status"] != "ok":
            continue
        a = e["analysis"]
        ts = e["captured_at"][11:19]
        entry = {
            "time": ts,
            "type": e.get("type", "snapshot"),
            "people": a.get("people_count", 0),
            "summary": a.get("overall_summary", a.get("activity_summary", "")),
            "concerns": a.get("safety_concerns", []),
        }
        timeline.append(entry)

    alert_summary = []
    for al in alerts:
        alert_summary.append({
            "time": al["timestamp"][11:19],
            "severity": al["severity"],
            "rule": al["rule"],
            "message": al["message"],
        })

    snap_count = len([e for e in events if e.get("type", "snapshot") == "snapshot"])
    video_count = len([e for e in events if e.get("type") == "video"])

    data = {
        "date": date_str,
        "total_captures": len(events),
        "snapshot_captures": snap_count,
        "video_captures": video_count,
        "total_alerts": len(alerts),
        "high_alerts": len([a for a in alerts if a["severity"] == "high"]),
        "timeline": timeline,
        "alerts": alert_summary,
    }
    return data, None


def generate_daily_report(date_str=None):
    """Generate a natural language daily report using Codex."""
    data, err = build_daily_data(date_str)
    if err:
        return err

    prompt = f"""Here is today's home monitoring data in JSON:

{json.dumps(data, indent=2)}

Write a concise daily report for the family. Include:
1. Overview (date, total captures, alert count)
2. Timeline highlights (key moments, who was present when)
3. Alert summary (group by severity, explain what happened)
4. Safety observations (recurring concerns)
5. Recommendations (if any)

Format for Discord (use **bold**, bullet points). Keep it under 1500 characters."""

    instructions = """You are a home monitoring report writer for a family in Bangalore.
Family: Father (Vinayak), Mother (Supreetha), Son (~4 yrs), Daughter (~1 yr), Caretaker, Cook.
Write warm but factual reports. Use Discord markdown formatting."""

    return call_codex_text(prompt, instructions)


def generate_weekly_report():
    """Generate a weekly report covering the last 7 days."""
    today = datetime.datetime.now()
    week_data = []
    for i in range(7):
        d = today - datetime.timedelta(days=i)
        date_str = d.strftime("%Y-%m-%d")
        data, _ = build_daily_data(date_str)
        if data:
            week_data.append(data)

    if not week_data:
        return "No data recorded this week."

    total_captures = sum(d["total_captures"] for d in week_data)
    total_alerts = sum(d["total_alerts"] for d in week_data)
    total_high = sum(d["high_alerts"] for d in week_data)

    prompt = f"""Here is this week's home monitoring summary:

Days with data: {len(week_data)}
Total captures: {total_captures}
Total alerts: {total_alerts} ({total_high} high severity)

Daily breakdown:
{json.dumps([{"date": d["date"], "captures": d["total_captures"], "alerts": d["total_alerts"], "high": d["high_alerts"]} for d in week_data], indent=2)}

Write a weekly family home report. Include:
1. Week overview (captures, alerts, days monitored)
2. Day-by-day highlights
3. Recurring patterns (who's home when, common activities)
4. Safety trends (are alerts decreasing?)
5. Recommendations for next week

Format for Discord markdown. Keep under 1800 characters."""

    instructions = """You are a home monitoring report writer for a family in Bangalore.
Family: Father (Vinayak), Mother (Supreetha), Son (~4 yrs), Daughter (~1 yr), Caretaker, Cook.
Write warm but factual weekly reports. Use Discord markdown."""

    return call_codex_text(prompt, instructions)


# ─── Alert Rules ────────────────────────────────────────────────────

def check_alerts(event):
    """Evaluate alert rules against an analysis event. Returns list of alerts."""
    if event["status"] != "ok":
        return []

    a = event["analysis"]
    alerts = []
    now = datetime.datetime.now()
    hour = now.hour

    # Rule 1: Kids alone (no adult present)
    people = a.get("people", [])
    has_adult = any(p.get("label", "") in ("adult_female", "adult_male") for p in people)
    has_kid = any(p.get("label", "") in ("child", "toddler") for p in people)
    if has_kid and not has_adult:
        alerts.append({
            "rule": "kids_unsupervised",
            "severity": "high",
            "message": "Children detected without adult supervision",
            "timestamp": now.isoformat(),
        })

    # Rule 2: Safety concerns flagged by vision model
    concerns = a.get("safety_concerns", [])
    for concern in concerns:
        # Skip generic clutter warnings
        lower = concern.lower()
        if any(word in lower for word in ("trip", "fall", "sharp", "hot", "danger", "hazard")):
            alerts.append({
                "rule": "safety_concern",
                "severity": "medium",
                "message": concern,
                "timestamp": now.isoformat(),
            })

    # Rule 3: No people detected (empty room during work hours)
    if a.get("people_count", 0) == 0 and 9 <= hour <= 18:
        alerts.append({
            "rule": "empty_room",
            "severity": "low",
            "message": "No one detected in living room during work hours",
            "timestamp": now.isoformat(),
        })

    # Rule 4: Unknown person
    unknown_people = [p for p in people if p.get("label", "") == "unknown"]
    if unknown_people:
        alerts.append({
            "rule": "unknown_person",
            "severity": "high",
            "message": f"Unknown person detected: {unknown_people[0].get('activity', 'unknown activity')}",
            "timestamp": now.isoformat(),
        })

    # Rule 5: Late night activity (kids after 11 PM)
    if hour >= 23 or hour < 5:
        if has_kid:
            alerts.append({
                "rule": "late_night_kids",
                "severity": "medium",
                "message": "Children detected awake late at night",
                "timestamp": now.isoformat(),
            })

    # Log alerts
    for alert in alerts:
        log_alert(alert)

    return alerts


# ─── Core pipeline ──────────────────────────────────────────────────

def analyze_snapshot(filepath):
    """Send a snapshot to Codex Vision and return the analysis."""
    with open(filepath, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    print(f"Sending to Codex Vision ({len(image_b64) // 1024} KB base64)...")
    result = call_codex_vision(image_b64, ANALYSIS_PROMPT)
    return result


def capture_and_analyze():
    """Full pipeline: capture -> analyze -> log -> check alerts. Returns (event, alerts)."""
    # Capture
    filepath = capture_snapshot()
    if not filepath:
        print("Failed to capture snapshot. Is the camera online?")
        return None, []

    # Analyze
    analysis = analyze_snapshot(filepath)

    # Log
    event = log_event(filepath, analysis, event_type="snapshot")

    # Check alerts
    alerts = check_alerts(event)

    # Print
    if event["status"] == "ok":
        summary = event["analysis"].get("overall_summary", "")
        people = event["analysis"].get("people_count", "?")
        print(f"  People: {people} | {summary}")
        if alerts:
            for al in alerts:
                print(f"  [{al['severity'].upper()}] {al['message']}")
    else:
        print(f"  [parse error] {event.get('analysis_raw', '')[:200]}")

    return event, alerts


def capture_and_analyze_clip(duration=30, keyframe_interval=5):
    """Full video pipeline: record clip -> extract keyframes -> multi-frame analyze -> log -> alerts.
    Returns (event, alerts, keyframe_paths)."""
    # Record clip
    clip_path = capture_clip(duration)
    if not clip_path:
        print("Failed to record clip. Is the camera online?")
        return None, [], []

    # Extract keyframes
    keyframe_paths = extract_keyframes(clip_path, interval=keyframe_interval)
    if not keyframe_paths:
        print("Failed to extract keyframes from clip.")
        return None, [], []

    # Load frames as base64
    images_b64 = []
    for kf in keyframe_paths:
        with open(kf, "rb") as f:
            images_b64.append(base64.b64encode(f.read()).decode("utf-8"))

    total_b64_kb = sum(len(b) for b in images_b64) // 1024
    print(f"Sending {len(images_b64)} frames to Codex Vision ({total_b64_kb} KB total)...")

    # Build the prompt with actual values
    prompt = VIDEO_ANALYSIS_PROMPT.format(
        frame_count=len(images_b64),
        duration=duration,
        interval=keyframe_interval,
    )

    # Analyze with multi-frame vision
    analysis = call_codex_vision_multi(images_b64, prompt)

    # Log
    event = log_video_event(clip_path, keyframe_paths, analysis, duration)

    # Check alerts (reuse same rules — works with video analysis too)
    alerts = check_alerts(event)

    # Print
    if event["status"] == "ok":
        summary = event["analysis"].get("activity_summary", "")
        people = event["analysis"].get("people_count", "?")
        movement = event["analysis"].get("movement_detected", False)
        print(f"  People: {people} | Movement: {movement}")
        print(f"  {summary}")
        if alerts:
            for al in alerts:
                print(f"  [{al['severity'].upper()}] {al['message']}")
    else:
        print(f"  [parse error] {event.get('analysis_raw', '')[:200]}")

    # Cleanup old clips periodically
    cleanup_old_clips(7)

    return event, alerts, keyframe_paths


# ─── Discord bot ────────────────────────────────────────────────────

SEVERITY_EMOJI = {"high": "\U0001f534", "medium": "\U0001f7e1", "low": "\U0001f535"}


def format_analysis_text(event):
    """Format an event into a readable Discord message."""
    if event["status"] != "ok":
        return f"Analysis failed: {event.get('analysis_raw', 'unknown error')[:500]}"
    a = event["analysis"]
    is_video = event.get("type") == "video"
    lines = []

    if is_video:
        dur = event.get("duration_seconds", "?")
        frames = len(event.get("keyframes", []))
        lines.append(f"\U0001f3ac **Video Clip** ({dur}s, {frames} frames)")
        lines.append(f"**{a.get('room', 'Unknown room')}**")
        lines.append(f"People: **{a.get('people_count', '?')}** | Movement: **{a.get('movement_detected', '?')}**")
        for p in a.get("people", []):
            movement = p.get("movement", "")
            lines.append(f"  \u2022 {p.get('label', '?')} \u2014 {p.get('activity', '?')} ({movement})")
        changes = a.get("scene_changes", [])
        if changes:
            lines.append("**Scene changes:**")
            for c in changes:
                lines.append(f"  \u2022 {c}")
        summary = a.get("activity_summary", "")
        if summary:
            lines.append(f"\n> {summary}")
    else:
        lines.append(f"**{a.get('room', 'Unknown room')}** \u2014 {a.get('timestamp', '?')}")
        lines.append(f"People: **{a.get('people_count', '?')}**")
        for p in a.get("people", []):
            lines.append(f"  \u2022 {p['label']} \u2014 {p['activity']} ({p['location_in_frame']})")

    concerns = a.get("safety_concerns", [])
    if concerns:
        lines.append("**Safety:**")
        for c in concerns:
            lines.append(f"  \u26a0 {c}")
    notes = a.get("notable_observations", [])
    if notes:
        lines.append("**Notes:**")
        for n in notes:
            lines.append(f"  \u2022 {n}")
    if not is_video:
        lines.append(f"\n> {a.get('overall_summary', '')}")
    return "\n".join(lines)


def format_alert_text(alerts):
    """Format alerts into a Discord message."""
    if not alerts:
        return ""
    lines = ["**--- ALERTS ---**"]
    for al in alerts:
        emoji = SEVERITY_EMOJI.get(al["severity"], "\u26aa")
        lines.append(f"{emoji} **{al['rule']}**: {al['message']}")
    return "\n".join(lines)


def cmd_discord():
    """Start the Discord bot with alert monitoring."""
    import discord

    DISCORD_TOKEN = os.getenv("DISCORD_BOT_TOKEN")
    if not DISCORD_TOKEN:
        print("DISCORD_BOT_TOKEN not set in .env")
        sys.exit(1)

    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    # Monitor state
    monitor_task = None
    monitor_channel = None
    monitor_interval = 300  # default 5 min
    monitor_mode = "snapshot"  # "snapshot" or "video"

    # Scheduler state
    schedule_enabled = True
    schedule_channel = None
    scheduler_task = None
    last_daily_report_date = None

    async def monitor_loop():
        """Background loop: capture, analyze, alert."""
        nonlocal monitor_channel
        await client.wait_until_ready()
        count = 0
        while True:
            try:
                count += 1
                loop = asyncio.get_event_loop()

                if monitor_mode == "video":
                    event, alerts, keyframe_paths = await loop.run_in_executor(
                        None, lambda: capture_and_analyze_clip(30, 5)
                    )
                else:
                    event, alerts = await loop.run_in_executor(None, capture_and_analyze)
                    keyframe_paths = []

                if event and alerts and monitor_channel:
                    alert_text = format_alert_text(alerts)
                    # For video, attach first keyframe as thumbnail
                    thumbnail = None
                    if monitor_mode == "video" and keyframe_paths:
                        thumbnail = keyframe_paths[0]
                    else:
                        thumbnail = event.get("snapshot")

                    if thumbnail and os.path.exists(thumbnail):
                        await monitor_channel.send(
                            content=f"**Auto-capture #{count}**\n{alert_text}\n\n{format_analysis_text(event)}",
                            file=discord.File(thumbnail),
                        )
                    else:
                        await monitor_channel.send(
                            f"**Auto-capture #{count}**\n{alert_text}\n\n{format_analysis_text(event)}"
                        )
                elif event and event["status"] == "ok" and monitor_channel:
                    if count % 10 == 0:
                        if monitor_mode == "video":
                            summary = event["analysis"].get("activity_summary", "")
                            people = event["analysis"].get("people_count", "?")
                        else:
                            summary = event["analysis"].get("overall_summary", "")
                            people = event["analysis"].get("people_count", "?")
                        mode_label = "\U0001f3ac" if monitor_mode == "video" else "\U0001f4cb"
                        await monitor_channel.send(
                            f"{mode_label} Check-in #{count}: {people} people \u2014 {summary}"
                        )

            except Exception as e:
                if monitor_channel:
                    await monitor_channel.send(f"\u274c Monitor error: {str(e)[:200]}")

            await asyncio.sleep(monitor_interval)

    async def scheduler_loop():
        """Background scheduler: sends daily report at 8 PM, weekly on Sundays."""
        nonlocal last_daily_report_date, schedule_channel
        await client.wait_until_ready()
        while True:
            try:
                now = datetime.datetime.now()
                today_str = now.strftime("%Y-%m-%d")

                # Daily report at 8 PM
                if (schedule_enabled and schedule_channel
                        and now.hour == 20 and now.minute < 2
                        and last_daily_report_date != today_str):
                    last_daily_report_date = today_str
                    loop = asyncio.get_event_loop()
                    report = await loop.run_in_executor(None, generate_daily_report)
                    await schedule_channel.send(f"\U0001f4ca **Daily Report \u2014 {today_str}**\n\n{report}")

                    # Weekly report on Sundays
                    if now.weekday() == 6:  # Sunday
                        weekly = await loop.run_in_executor(None, generate_weekly_report)
                        await schedule_channel.send(f"\U0001f4c5 **Weekly Report**\n\n{weekly}")

            except Exception as e:
                if schedule_channel:
                    await schedule_channel.send(f"\u274c Scheduler error: {str(e)[:200]}")

            await asyncio.sleep(60)  # check every minute

    @client.event
    async def on_ready():
        nonlocal scheduler_task, schedule_channel
        print(f"Discord bot ready: {client.user}")
        print("Commands: !snap, !clip, !summary, !status, !monitor, !alerts, !report, !schedule")
        # Auto-start scheduler (will use the first channel a message comes from)
        if not scheduler_task or scheduler_task.done():
            scheduler_task = asyncio.create_task(scheduler_loop())

    @client.event
    async def on_message(message):
        nonlocal monitor_task, monitor_channel, monitor_interval, monitor_mode
        nonlocal schedule_enabled, schedule_channel

        if message.author == client.user:
            return

        text = message.content.strip().lower()

        # ── !snap ──
        if text == "!snap":
            await message.channel.send("\U0001f4f8 Capturing snapshot...")
            loop = asyncio.get_event_loop()
            event, alerts = await loop.run_in_executor(None, capture_and_analyze)
            if not event:
                await message.channel.send("\u274c Failed to capture. Is the camera online?")
                return
            content = format_analysis_text(event)
            if alerts:
                content += "\n\n" + format_alert_text(alerts)
            snapshot_path = event.get("snapshot")
            if snapshot_path and os.path.exists(snapshot_path):
                await message.channel.send(
                    content=content,
                    file=discord.File(snapshot_path),
                )
            else:
                await message.channel.send(content)

        # ── !clip [secs] ──
        elif text.startswith("!clip"):
            parts = text.split()
            duration = 30
            if len(parts) >= 2:
                try:
                    duration = max(10, min(120, int(parts[1])))
                except ValueError:
                    duration = 30
            await message.channel.send(f"\U0001f3ac Recording {duration}s clip...")
            loop = asyncio.get_event_loop()
            event, alerts, keyframe_paths = await loop.run_in_executor(
                None, lambda: capture_and_analyze_clip(duration, 5)
            )
            if not event:
                await message.channel.send("\u274c Failed to record clip. Is the camera online?")
                return
            content = format_analysis_text(event)
            if alerts:
                content += "\n\n" + format_alert_text(alerts)
            # Send first and last keyframe for visual context
            files = []
            if keyframe_paths:
                files.append(discord.File(keyframe_paths[0], filename="first_frame.jpg"))
                if len(keyframe_paths) > 1:
                    files.append(discord.File(keyframe_paths[-1], filename="last_frame.jpg"))
            if files:
                await message.channel.send(content=content, files=files)
            else:
                await message.channel.send(content)

        # ── !summary ──
        elif text == "!summary":
            events = read_events()
            if not events:
                await message.channel.send("No events logged today.")
                return
            lines = [f"**Today's Events** ({len(events)} captures)\n"]
            for e in events:
                ts = e["captured_at"][11:19]
                etype = e.get("type", "snapshot")
                icon = "\U0001f3ac" if etype == "video" else "\U0001f4f8"
                if e["status"] == "ok":
                    a = e["analysis"]
                    people = a.get("people_count", "?")
                    summary = a.get("overall_summary", a.get("activity_summary", ""))
                    lines.append(f"{icon} `{ts}` \u2014 {people} people \u2014 {summary}")
                else:
                    lines.append(f"{icon} `{ts}` \u2014 \u274c analysis error")
            text_out = "\n".join(lines)
            if len(text_out) > 1900:
                text_out = text_out[:1900] + "\n...(truncated)"
            await message.channel.send(text_out)

        # ── !status ──
        elif text == "!status":
            events = read_events()
            log_path = today_log_path()
            snap_count = len([f for f in os.listdir(SNAPSHOT_DIR) if f.endswith(".jpg")])
            clip_count = len([f for f in os.listdir(CLIP_DIR) if f.endswith(".mp4")])
            today_alerts = read_alerts()
            monitoring = "ON" if monitor_task and not monitor_task.done() else "OFF"
            mon_detail = ""
            if monitoring == "ON":
                mon_detail = f" ({monitor_mode}, every {monitor_interval}s)"
            lines = [
                "**Home Monitor Status**",
                f"Camera: `{RTSP_URL.split('@')[1].split('/')[0]}`",
                f"Today's events: {len(events)}",
                f"Today's alerts: {len(today_alerts)}",
                f"Total snapshots: {snap_count}",
                f"Total clips: {clip_count}",
                f"Auto-monitor: **{monitoring}**{mon_detail}",
                f"Auto-reports: **{'ON' if schedule_enabled else 'OFF'}** (daily 8 PM)",
                f"Event log: `{log_path}`",
            ]
            if events:
                last = events[-1]
                etype = last.get("type", "snapshot")
                lines.append(f"Last capture: `{last['captured_at'][11:19]}` ({etype})")
            await message.channel.send("\n".join(lines))

        # ── !monitor start/stop/video ──
        elif text.startswith("!monitor"):
            parts = text.split()
            if len(parts) < 2:
                await message.channel.send(
                    "Usage:\n"
                    "`!monitor start [seconds]` \u2014 auto-capture snapshots\n"
                    "`!monitor video [seconds]` \u2014 auto-capture clips\n"
                    "`!monitor stop` \u2014 stop auto-capture"
                )
                return

            action = parts[1]

            if action in ("start", "video"):
                if monitor_task and not monitor_task.done():
                    await message.channel.send(
                        f"Monitor already running ({monitor_mode}, every {monitor_interval}s). "
                        "Use `!monitor stop` first."
                    )
                    return
                if len(parts) >= 3:
                    try:
                        monitor_interval = max(60, int(parts[2]))
                    except ValueError:
                        monitor_interval = 300
                monitor_mode = "video" if action == "video" else "snapshot"
                monitor_channel = message.channel
                monitor_task = asyncio.create_task(monitor_loop())
                mode_label = "\U0001f3ac video clips (30s)" if monitor_mode == "video" else "\U0001f4f8 snapshots"
                await message.channel.send(
                    f"\U0001f7e2 **Monitor started** \u2014 {mode_label} every {monitor_interval}s\n"
                    f"Alerts will be posted here. Use `!monitor stop` to stop."
                )

            elif action == "stop":
                if monitor_task and not monitor_task.done():
                    monitor_task.cancel()
                    monitor_task = None
                    await message.channel.send("\U0001f534 **Monitor stopped.**")
                else:
                    await message.channel.send("Monitor is not running.")

        # ── !alerts ──
        elif text == "!alerts":
            today_alerts = read_alerts()
            if not today_alerts:
                await message.channel.send("No alerts today. All clear.")
                return
            lines = [f"**Today's Alerts** ({len(today_alerts)} total)\n"]
            for al in today_alerts:
                ts = al["timestamp"][11:19]
                emoji = SEVERITY_EMOJI.get(al["severity"], "\u26aa")
                lines.append(f"`{ts}` {emoji} **{al['rule']}**: {al['message']}")
            text_out = "\n".join(lines)
            if len(text_out) > 1900:
                text_out = text_out[:1900] + "\n...(truncated)"
            await message.channel.send(text_out)

        # ── !report ──
        elif text.startswith("!report"):
            parts = text.split()
            if len(parts) >= 2 and parts[1] == "weekly":
                await message.channel.send("\U0001f4c5 Generating weekly report...")
                loop = asyncio.get_event_loop()
                report = await loop.run_in_executor(None, generate_weekly_report)
                await message.channel.send(f"\U0001f4c5 **Weekly Report**\n\n{report}")
            else:
                await message.channel.send("\U0001f4ca Generating daily report...")
                loop = asyncio.get_event_loop()
                report = await loop.run_in_executor(None, generate_daily_report)
                today_str = datetime.datetime.now().strftime("%Y-%m-%d")
                await message.channel.send(f"\U0001f4ca **Daily Report \u2014 {today_str}**\n\n{report}")

        # ── !schedule ──
        elif text.startswith("!schedule"):
            parts = text.split()
            if len(parts) < 2:
                state = "ON" if schedule_enabled else "OFF"
                await message.channel.send(
                    f"Auto-reports: **{state}** (daily at 8 PM)\n"
                    "Usage: `!schedule on` or `!schedule off`"
                )
                return
            if parts[1] == "on":
                schedule_enabled = True
                schedule_channel = message.channel
                await message.channel.send(
                    "\U0001f4ca **Auto-reports enabled.** Daily report at 8 PM in this channel."
                )
            elif parts[1] == "off":
                schedule_enabled = False
                await message.channel.send("\U0001f4ca **Auto-reports disabled.**")

        # Set schedule channel on first message if not set
        if not schedule_channel:
            schedule_channel = message.channel

    print("Starting Discord bot...")
    client.run(DISCORD_TOKEN)


# ─── CLI ────────────────────────────────────────────────────────────

def cmd_single():
    """Single capture + analyze."""
    print("=== Home Monitor — Single Capture ===\n")
    event, alerts = capture_and_analyze()
    if event and event["status"] == "ok":
        print(f"\nLogged to: {today_log_path()}")
        print(json.dumps(event["analysis"], indent=2))
        if alerts:
            print(f"\nAlerts: {len(alerts)}")
            for al in alerts:
                print(f"  [{al['severity'].upper()}] {al['rule']}: {al['message']}")


def cmd_loop(interval):
    """Continuous monitoring loop."""
    print(f"=== Home Monitor — Loop (every {interval}s) ===")
    print(f"Event log: {today_log_path()}")
    print("Press Ctrl+C to stop.\n")
    count = 0
    try:
        while True:
            count += 1
            now = datetime.datetime.now().strftime("%H:%M:%S")
            print(f"\n[{now}] Capture #{count}")
            capture_and_analyze()
            print(f"Waiting {interval}s...")
            time.sleep(interval)
    except KeyboardInterrupt:
        print(f"\nStopped after {count} captures.")


def cmd_history(n):
    """Print recent events."""
    events = read_events(n)
    if not events:
        print("No events logged today.")
        return
    print(f"=== Today's Events ({len(events)} shown) ===\n")
    for e in events:
        ts = e["captured_at"][:19].replace("T", " ")
        etype = e.get("type", "snapshot")
        icon = "[VIDEO]" if etype == "video" else "[SNAP] "
        if e["status"] == "ok":
            a = e["analysis"]
            people = a.get("people_count", "?")
            summary = a.get("overall_summary", a.get("activity_summary", ""))
            print(f"{icon} [{ts}] {people} people — {summary}")
        else:
            print(f"{icon} [{ts}] [error] {e.get('analysis_raw', '')[:100]}")


def main():
    parser = argparse.ArgumentParser(description="Home Monitor")
    parser.add_argument("--loop", type=int, metavar="SECONDS",
                        help="Continuous capture every N seconds")
    parser.add_argument("--history", nargs="?", type=int, const=20, metavar="N",
                        help="Show last N events (default 20)")
    parser.add_argument("--discord", action="store_true",
                        help="Start Discord bot with monitoring")
    args = parser.parse_args()

    if args.discord:
        cmd_discord()
    elif args.history is not None:
        cmd_history(args.history)
    elif args.loop:
        cmd_loop(args.loop)
    else:
        cmd_single()


if __name__ == "__main__":
    main()
