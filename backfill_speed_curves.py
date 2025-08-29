#!/usr/bin/env python3
"""
Backfill helper to persist normalized speed curves into the database for all sessions.

- Iterates existing sessions from the DB
- Attempts to find the source CSV by matching track/date in csv/ directory filenames
- Reuses the existing pipeline (cmdline.parse_file) to compute curves if needed
- Imports any existing legacy JSON curve files into DB as a fast path

Usage:
    python backfill_speed_curves.py  # processes all sessions

Notes:
- This script is conservative and will skip sessions it cannot map to a CSV file.
- It only inserts/updates curves in DB; it does not remove legacy JSON files.
"""

import asyncio
import glob
import json
import os
import re
import sys
from typing import Optional

from database import LapTimeDatabase
from cmdline import parse_file


def _parse_header(upload_header):
    """
    Extract track_name, date_utc, session_date, lap_times and sector_times from header lines.
    Returns (track_name, date_utc, session_date, laps_by_num: dict, sectors_by_lap: dict)
    """
    track_name = "Unknown Track"
    session_date = "Unknown Date"
    date_utc = ""
    sectors_by_lap = {}
    laps_by_num = {}

    for row in upload_header:
        if row.startswith("Track,"):
            track_name = row.split(",")[1].strip()
        elif row.startswith("Date UTC,"):
            date_utc = row.split(",")[1].strip()
        elif row.startswith("Date,"):
            session_date = row.split(",")[1].strip()

        if row.startswith("Lap "):
            parts = row.split(",")
            try:
                lap_number = int(parts[0].split()[1])
            except Exception:
                continue
            try:
                lap_time = float(parts[1].strip())
            except Exception:
                lap_time = 0.0
            laps_by_num[lap_number] = lap_time
            # sectors
            sector_list = []
            if len(parts) > 3 and parts[2].strip() == "sectors":
                for i in range(3, len(parts)):
                    try:
                        st = float(parts[i].strip())
                        if st > 0:
                            sector_list.append(st)
                    except Exception:
                        continue
            sectors_by_lap[lap_number] = sector_list

    return track_name, date_utc, session_date, laps_by_num, sectors_by_lap


def _resample_curve(points, sample_count=200):
    """
    Resample a list of (frame_offset, speed) pairs to fixed-length curve using nearest sample.
    Returns list[float].
    """
    if not points:
        return None
    frames = [fi for fi, _ in points]
    speeds = [sp for _, sp in points]
    total = frames[-1] if frames else 0
    if total <= 0:
        return None
    out = []
    for i in range(sample_count):
        frac = i / float(sample_count - 1)
        target = frac * total
        lo, hi = 0, len(frames) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if frames[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        idx = max(0, min(lo, len(frames) - 1))
        out.append(float(speeds[idx]))
    return out


def _collect_lap_speed_points(csv_rows):
    """Return dict lap_num -> list[(frame_offset_from_lap_start, speed)]."""
    result = {}
    current_lap = 0
    lap_start = None
    for row in csv_rows:
        try:
            lap = int(row.get("Lap", 0))
            frame = int(row.get("Record"))
            speed = float(row.get("Speed"))
        except Exception:
            continue
        if lap <= 0:
            continue
        if lap != current_lap:
            current_lap = lap
            lap_start = frame
            result.setdefault(lap, [])
        if lap_start is None:
            continue
        result[lap].append((frame - lap_start, speed))
    return result


async def process_csv_fast(csv_path: str, db: LapTimeDatabase) -> bool:
    """
    Fast path: read a CSV once and populate DB with session, laps, sectors, and speed curves.
    Avoids running the heavy rendering pipeline.
    """
    import csv as _csv

    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            upload_header = []
            tmp_lines = []
            beyond = False
            for line in f:
                if beyond:
                    tmp_lines.append(line)
                else:
                    upload_header.append(line)
                if line == "\n":
                    beyond = True

        track_name, date_utc, session_date, laps_by_num, sectors_by_lap = _parse_header(upload_header)
        session_id = db.get_or_create_session(date_utc, track_name, session_date)

        # Store laps and sectors
        for lap_num in sorted(laps_by_num.keys()):
            db.store_lap_with_sectors(
                session_id, lap_num, laps_by_num[lap_num], sectors_by_lap.get(lap_num, [])
            )

        # Parse body rows into dicts
        reader = _csv.DictReader(tmp_lines)
        rows = [r for r in reader]

        # Compute lap speed points and resample per lap
        lap_points = _collect_lap_speed_points(rows)
        for lap_num, pts in lap_points.items():
            curve = _resample_curve(pts, sample_count=200)
            if curve:
                db.upsert_speed_curve(session_id, lap_num, curve)

        return True

    except Exception as e:
        print(f"Fast ingest failed for {os.path.basename(csv_path)}: {e}")
        return False


def _find_csv_for_session(track_name: str, session_date: str) -> Optional[str]:
    """
    Best-effort locate a CSV file for the given track/session date.
    We try a few filename patterns inside csv/.
    """
    # Normalize unsafe chars for filenames
    safe_track = re.sub(r"[^A-Za-z0-9_\-]+", "_", track_name)
    safe_date = re.sub(r"[^A-Za-z0-9_\-]+", "_", session_date)

    # Candidate patterns
    patterns = [
        f"csv/*{safe_track}*{safe_date}*.csv",
        f"csv/*{safe_date}*{safe_track}*.csv",
        f"csv/*{safe_date}*.csv",
        f"csv/*{safe_track}*.csv",
    ]
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            # pick the shortest path (heuristic) or first
            matches.sort(key=len)
            return matches[0]
    return None


async def _reprocess_csv_and_persist(csv_path: str) -> bool:
    """
    Re-run the parse pipeline for a single CSV to compute and persist speed curves.
    The pipeline will upsert curves into DB during processing.
    """
    try:
        await parse_file(csv_path)
        return True
    except Exception as e:
        print(f"Failed to reprocess {csv_path}: {e}")
        return False


def _import_legacy_json_curves_to_db(db: LapTimeDatabase, session_id: int, track_name: str, session_date: str) -> int:
    """
    Import existing legacy JSON curve files for this session into DB.
    Returns count of curves imported.
    """
    imported = 0
    base_dir = os.path.join("csv", "speed_curves")
    pattern = os.path.join(base_dir, f"{track_name}_{session_date}_lap*.json")
    for path in glob.glob(pattern):
        try:
            lap_match = re.search(r"lap(\d+)\.json$", path)
            if not lap_match:
                continue
            lap_number = int(lap_match.group(1))
            with open(path, "r", encoding="utf-8") as f:
                points = json.load(f)
                if isinstance(points, list) and points:
                    ok = db.upsert_speed_curve(session_id, lap_number, points)
                    if ok:
                        imported += 1
        except Exception:
            # Continue with next
            pass
    return imported


async def main():
    db = LapTimeDatabase()

    sessions = db.list_sessions()
    if not sessions:
        print("No sessions found in DB. Nothing to backfill.")
        return

    total_imported = 0
    total_reprocessed = 0

    for session_id, track_name, session_date in sessions:
        print(f"\nProcessing session {session_id} - {track_name} @ {session_date}")

        # Fast path: import any legacy curves first
        imported = _import_legacy_json_curves_to_db(db, session_id, track_name, session_date)
        if imported:
            total_imported += imported
            print(f"  Imported {imported} legacy curve(s) from JSON")

        # If we already imported some curves, we might still be missing others
        # Try to reprocess the source CSV if available
        csv_path = _find_csv_for_session(track_name, session_date)
        if csv_path:
            # Prefer fast ingest (no rendering). Fallback to full pipeline if needed.
            print(f"  Ingesting CSV into DB (fast): {os.path.basename(csv_path)}")
            ok = await process_csv_fast(csv_path, db)
            if not ok:
                print("  Fast ingest failed; attempting full pipeline reprocess")
                ok = await _reprocess_csv_and_persist(csv_path)
            if ok:
                total_reprocessed += 1
        else:
            print("  Could not find matching CSV file; skipping reprocess")

    print("\nBackfill complete")
    print(f"  Imported from JSON: {total_imported}")
    print(f"  Reprocessed CSVs:  {total_reprocessed}")


if __name__ == "__main__":
    asyncio.run(main())
