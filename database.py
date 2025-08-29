"""
Database module for storing lap times and sector data
"""

import logging
import sqlite3
import json
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


class LapTimeDatabase:
    def __init__(self, db_path: str = "laptimes.db"):
        self.db_path = db_path
        self.init_database()

    def init_database(self):
        """Initialize the database with required tables"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Create sessions table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date_utc TEXT NOT NULL,
                    track_name TEXT NOT NULL,
                    session_date TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """
            )

            # Create laps table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS laps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    lap_number INTEGER NOT NULL,
                    lap_time REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions (id),
                    UNIQUE(session_id, lap_number)
                )
            """
            )

            # Create sectors table
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS sectors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lap_id INTEGER NOT NULL,
                    sector_number INTEGER NOT NULL,
                    sector_time REAL NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (lap_id) REFERENCES laps (id),
                    UNIQUE(lap_id, sector_number)
                )
            """
            )

            # Create indexes for better performance
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_track_date ON sessions (track_name, session_date)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_laps_session ON laps (session_id)"
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_sectors_lap ON sectors (lap_id)"
            )

            # Create speed_curves table to persist normalized lap speed curves
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS speed_curves (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    lap_number INTEGER NOT NULL,
                    points_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions (id),
                    UNIQUE(session_id, lap_number)
                )
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_speed_curves_session_lap ON speed_curves (session_id, lap_number)"
            )

            # Create lean_curves table to persist normalized lap lean curves
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS lean_curves (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    lap_number INTEGER NOT NULL,
                    points_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions (id),
                    UNIQUE(session_id, lap_number)
                )
                """
            )
            cursor.execute(
                "CREATE INDEX IF NOT EXISTS idx_lean_curves_session_lap ON lean_curves (session_id, lap_number)"
            )

            conn.commit()
            logger.info("Database initialized successfully")

    def get_or_create_session(
        self, date_utc: str, track_name: str, session_date: str
    ) -> int:
        """Get existing session or create new one"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Try to find existing session
            cursor.execute(
                """
                SELECT id FROM sessions
                WHERE date_utc = ? AND track_name = ? AND session_date = ?
            """,
                (date_utc, track_name, session_date),
            )

            result = cursor.fetchone()
            if result:
                logger.info("Found existing session ID: %s", result[0])
                return result[0]

            # Create new session
            cursor.execute(
                """
                INSERT INTO sessions (date_utc, track_name, session_date)
                VALUES (?, ?, ?)
            """,
                (date_utc, track_name, session_date),
            )

            session_id = cursor.lastrowid
            conn.commit()
            logger.info("Created new session ID: %s", session_id)
            return session_id

    def store_lap_with_sectors(
        self,
        session_id: int,
        lap_number: int,
        lap_time: float,
        sector_times: List[float],
    ) -> bool:
        """Store lap time and its sectors (avoid duplicates)"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            try:
                # Check if lap already exists
                cursor.execute(
                    "SELECT id FROM laps WHERE session_id = ? AND lap_number = ?",
                    (session_id, lap_number),
                )
                existing_lap = cursor.fetchone()

                if existing_lap:
                    logger.debug(
                        "Lap %s already exists for session %s", lap_number, session_id
                    )
                    return False

                # Insert lap
                cursor.execute(
                    """
                    INSERT INTO laps (session_id, lap_number, lap_time)
                    VALUES (?, ?, ?)
                """,
                    (session_id, lap_number, lap_time),
                )

                lap_id = cursor.lastrowid

                # Insert sectors
                for sector_num, sector_time in enumerate(sector_times, 1):
                    if sector_time > 0:  # Only store valid sector times
                        cursor.execute(
                            """
                            INSERT INTO sectors (lap_id, sector_number, sector_time)
                            VALUES (?, ?, ?)
                        """,
                            (lap_id, sector_num, sector_time),
                        )

                conn.commit()
                logger.info(
                    "Stored lap %s: %ss with %s sectors", lap_number, lap_time, len(sector_times)
                )
                return True

            except sqlite3.IntegrityError as e:
                logger.warning("Lap %s already exists: %s", lap_number, e)
                return False

    def store_lap(self, session_id: int, lap_number: int, lap_time: float) -> bool:
        """Store individual lap time (avoid duplicates)"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            try:
                # Check if lap already exists
                cursor.execute(
                    "SELECT id FROM laps WHERE session_id = ? AND lap_number = ?",
                    (session_id, lap_number),
                )
                existing_lap = cursor.fetchone()

                if existing_lap:
                    logger.debug(
                        "Lap %s already exists for session %s", lap_number, session_id
                    )
                    return False

                # Insert lap
                cursor.execute(
                    """
                    INSERT INTO laps (session_id, lap_number, lap_time)
                    VALUES (?, ?, ?)
                """,
                    (session_id, lap_number, lap_time),
                )

                conn.commit()
                logger.info("Stored lap %s: %ss", lap_number, lap_time)
                return True

            except sqlite3.IntegrityError as e:
                logger.warning("Lap %s already exists: %s", lap_number, e)
                return False

    def store_sector(
        self, session_id: int, lap_number: int, sector_number: int, sector_time: float
    ) -> bool:
        """Store individual sector time"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            try:
                # Get lap_id
                cursor.execute(
                    "SELECT id FROM laps WHERE session_id = ? AND lap_number = ?",
                    (session_id, lap_number),
                )
                lap_result = cursor.fetchone()

                if not lap_result:
                    logger.warning(
                        "Lap %s not found for session %s", lap_number, session_id
                    )
                    return False

                lap_id = lap_result[0]

                # Check if sector already exists
                cursor.execute(
                    "SELECT id FROM sectors WHERE lap_id = ? AND sector_number = ?",
                    (lap_id, sector_number),
                )
                existing_sector = cursor.fetchone()

                if existing_sector:
                    logger.debug(
                        "Sector %s already exists for lap %s", sector_number, lap_number
                    )
                    return False

                # Insert sector
                cursor.execute(
                    """
                    INSERT INTO sectors (lap_id, sector_number, sector_time)
                    VALUES (?, ?, ?)
                """,
                    (lap_id, sector_number, sector_time),
                )

                conn.commit()
                logger.info(
                    "Stored sector %s for lap %s: %ss", sector_number, lap_number, sector_time
                )
                return True

            except sqlite3.IntegrityError as e:
                logger.warning(
                    "Sector %s for lap %s already exists: %s", sector_number, lap_number, e
                )
                return False

    def get_fastest_lap_in_session(
        self, session_id: int
    ) -> Optional[Tuple[int, float]]:
        """Get the fastest lap number and time in a session"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT lap_number, lap_time
                FROM laps
                WHERE session_id = ?
                ORDER BY lap_time ASC
                LIMIT 1
            """,
                (session_id,),
            )
            return cursor.fetchone()

    def get_fastest_lap_overall(
        self, track_name: str
    ) -> Optional[Tuple[int, float, str]]:
        """Get the fastest lap overall for a track"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT l.lap_number, l.lap_time, s.session_date
                FROM laps l
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ?
                ORDER BY l.lap_time ASC
                LIMIT 1
            """,
                (track_name,),
            )
            return cursor.fetchone()

    def get_fastest_sector_in_session(
        self, session_id: int, sector_number: int
    ) -> Optional[float]:
        """Get fastest sector time in a session"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MIN(sect.sector_time)
                FROM sectors sect
                JOIN laps l ON sect.lap_id = l.id
                WHERE l.session_id = ? AND sect.sector_number = ?
            """,
                (session_id, sector_number),
            )
            result = cursor.fetchone()
            return result[0] if result and result[0] else None

    def get_fastest_sector_overall(
        self, track_name: str, sector_number: int
    ) -> Optional[float]:
        """Get fastest sector time overall for a track"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MIN(sect.sector_time)
                FROM sectors sect
                JOIN laps l ON sect.lap_id = l.id
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND sect.sector_number = ?
            """,
                (track_name, sector_number),
            )
            result = cursor.fetchone()
            return result[0] if result and result[0] else None

    def get_session_laps(self, session_id: int) -> List[Tuple[int, float, List[float]]]:
        """Get all laps with sectors for a session"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Get laps
            cursor.execute(
                """
                SELECT id, lap_number, lap_time
                FROM laps
                WHERE session_id = ?
                ORDER BY lap_number
            """,
                (session_id,),
            )

            laps = []
            for lap_id, lap_number, lap_time in cursor.fetchall():
                # Get sectors for this lap
                cursor.execute(
                    """
                    SELECT sector_time
                    FROM sectors
                    WHERE lap_id = ?
                    ORDER BY sector_number
                """,
                    (lap_id,),
                )

                sectors = [row[0] for row in cursor.fetchall()]
                laps.append((lap_number, lap_time, sectors))

            return laps

    def list_sessions(self) -> List[Tuple[int, str, str]]:
        """
        Return a list of sessions as tuples: (id, track_name, session_date)
        Ordered by session_date ascending for deterministic iteration.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, track_name, session_date
                FROM sessions
                ORDER BY session_date ASC, id ASC
                """
            )
            return [(int(r[0]), str(r[1]), str(r[2])) for r in cursor.fetchall()]

    def get_fastest_lap_up_to_date(self, session_date: str, track_name: str) -> Optional[float]:
        """
        Get the fastest lap time in database up to the given session date for this track.

        Args:
            session_date: Date string in format used by sessions (e.g., "01/08/2025")
            track_name: Name of the track

        Returns:
            Fastest lap time as float, or None if no laps found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MIN(l.lap_time)
                FROM laps l
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.session_date <= ?
                """,
                (track_name, session_date),
            )

            result = cursor.fetchone()
            return result[0] if result and result[0] is not None else None

    def get_fastest_sector_up_to_date(self, session_date: str, track_name: str, sector_number: int) -> Optional[float]:
        """
        Get the fastest sector time in database up to the given session date for this track and sector.

        Args:
            session_date: Date string in format used by sessions (e.g., "01/08/2025")
            track_name: Name of the track
            sector_number: Sector number (1, 2, 3, etc.)

        Returns:
            Fastest sector time as float, or None if no sectors found
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MIN(sec.sector_time)
                FROM sectors sec
                JOIN laps l ON sec.lap_id = l.id
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.session_date <= ? AND sec.sector_number = ?
                """,
                (track_name, session_date, sector_number),
            )

            result = cursor.fetchone()
            return result[0] if result and result[0] is not None else None

    # New datetime-aware helpers (use sessions.date_utc for ordering)
    def get_fastest_lap_up_to_datetime(self, date_utc: str, track_name: str) -> Optional[float]:
        """Return min lap_time where session.date_utc <= given timestamp for track."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MIN(l.lap_time)
                FROM laps l
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.date_utc <= ?
                """,
                (track_name, date_utc),
            )
            row = cursor.fetchone()
            return row[0] if row and row[0] is not None else None

    def get_fastest_sector_up_to_datetime(self, date_utc: str, track_name: str, sector_number: int) -> Optional[float]:
        """Return min sector_time where session.date_utc <= given timestamp for track/sector."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MIN(sec.sector_time)
                FROM sectors sec
                JOIN laps l ON sec.lap_id = l.id
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.date_utc <= ? AND sec.sector_number = ?
                """,
                (track_name, date_utc, sector_number),
            )
            row = cursor.fetchone()
            return row[0] if row and row[0] is not None else None

    def get_fastest_sector_before_datetime(self, date_utc: str, track_name: str, sector_number: int) -> Optional[float]:
        """Return min sector_time where session.date_utc < given timestamp for track/sector."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT MIN(sec.sector_time)
                FROM sectors sec
                JOIN laps l ON sec.lap_id = l.id
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.date_utc < ? AND sec.sector_number = ?
                """,
                (track_name, date_utc, sector_number),
            )
            row = cursor.fetchone()
            return row[0] if row and row[0] is not None else None

    def get_fastest_lap_up_to_date_details(self, session_date: str, track_name: str) -> Optional[Tuple[str, int, float]]:
        """
        Return details of the fastest lap up to the session date for a track.

        Returns a tuple of (session_date, lap_number, lap_time), or None if missing.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT s.session_date, l.lap_number, l.lap_time
                FROM laps l
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.session_date <= ?
                ORDER BY l.lap_time ASC, s.session_date ASC
                LIMIT 1
                """,
                (track_name, session_date),
            )
            row = cursor.fetchone()
            if row:
                return row[0], int(row[1]), float(row[2])
            return None

    def get_fastest_lap_before_date_details(self, session_date: str, track_name: str) -> Optional[Tuple[str, int, float]]:
        """
        Return details of the fastest lap strictly before the session date for a track.

        Returns a tuple of (session_date, lap_number, lap_time), or None if missing.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT s.session_date, l.lap_number, l.lap_time
                FROM laps l
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.session_date < ?
                ORDER BY l.lap_time ASC, s.session_date ASC
                LIMIT 1
                """,
                (track_name, session_date),
            )
            row = cursor.fetchone()
            if row:
                return row[0], int(row[1]), float(row[2])
            return None

    def get_fastest_lap_up_to_datetime_details(self, date_utc: str, track_name: str) -> Optional[Tuple[str, int, float]]:
        """Return (session_date, lap_number, lap_time) for fastest lap with s.date_utc <= date_utc."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT s.session_date, l.lap_number, l.lap_time
                FROM laps l
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.date_utc <= ?
                ORDER BY l.lap_time ASC, s.date_utc ASC
                LIMIT 1
                """,
                (track_name, date_utc),
            )
            row = cursor.fetchone()
            if row:
                return row[0], int(row[1]), float(row[2])
            return None

    def get_fastest_lap_before_datetime_details(self, date_utc: str, track_name: str) -> Optional[Tuple[str, int, float]]:
        """Return (session_date, lap_number, lap_time) for fastest lap with s.date_utc < date_utc."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT s.session_date, l.lap_number, l.lap_time
                FROM laps l
                JOIN sessions s ON l.session_id = s.id
                WHERE s.track_name = ? AND s.date_utc < ?
                ORDER BY l.lap_time ASC, s.date_utc ASC
                LIMIT 1
                """,
                (track_name, date_utc),
            )
            row = cursor.fetchone()
            if row:
                return row[0], int(row[1]), float(row[2])
            return None

    # ------------- Speed Curves (persisted normalized per-lap arrays) -------------

    def get_session_id_by_track_and_date(self, track_name: str, session_date: str) -> Optional[int]:
        """Return session id for a given track and session_date, or None if not found."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id FROM sessions
                WHERE track_name = ? AND session_date = ?
                LIMIT 1
                """,
                (track_name, session_date),
            )
            row = cursor.fetchone()
            return int(row[0]) if row else None

    def upsert_speed_curve(self, session_id: int, lap_number: int, points: List[float]) -> bool:
        """Insert or update a normalized speed curve for a session+lap.

        Stores the list of floats as a JSON string.
        Returns True if a row was inserted or updated successfully.
        """
        payload = json.dumps(list(points))
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Try UPDATE first
            cursor.execute(
                """
                UPDATE speed_curves
                SET points_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ? AND lap_number = ?
                """,
                (payload, session_id, lap_number),
            )
            if cursor.rowcount and cursor.rowcount > 0:
                conn.commit()
                return True
            # Otherwise INSERT
            try:
                cursor.execute(
                    """
                    INSERT INTO speed_curves (session_id, lap_number, points_json)
                    VALUES (?, ?, ?)
                    """,
                    (session_id, lap_number, payload),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                # Race or unique constraint hit: do an UPDATE as fallback
                cursor.execute(
                    """
                    UPDATE speed_curves
                    SET points_json = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = ? AND lap_number = ?
                    """,
                    (payload, session_id, lap_number),
                )
                conn.commit()
                return True

    def get_speed_curve(self, session_id: int, lap_number: int) -> Optional[List[float]]:
        """Return the stored speed curve points for a given session and lap, if present."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT points_json FROM speed_curves
                WHERE session_id = ? AND lap_number = ?
                LIMIT 1
                """,
                (session_id, lap_number),
            )
            row = cursor.fetchone()
            if not row or not row[0]:
                return None

    # ---------------- Lean Curves ----------------

    def upsert_lean_curve(self, session_id: int, lap_number: int, points: List[float]) -> bool:
        """Insert or update normalized lean curve for a session+lap."""
        payload = json.dumps(list(points))
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Try UPDATE first
            cursor.execute(
                """
                UPDATE lean_curves
                SET points_json = ?, updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ? AND lap_number = ?
                """,
                (payload, session_id, lap_number),
            )
            if cursor.rowcount and cursor.rowcount > 0:
                conn.commit()
                return True
            try:
                cursor.execute(
                    """
                    INSERT INTO lean_curves (session_id, lap_number, points_json)
                    VALUES (?, ?, ?)
                    """,
                    (session_id, lap_number, payload),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                cursor.execute(
                    """
                    UPDATE lean_curves
                    SET points_json = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = ? AND lap_number = ?
                    """,
                    (payload, session_id, lap_number),
                )
                conn.commit()
                return True

    def get_lean_curve(self, session_id: int, lap_number: int) -> Optional[List[float]]:
        """Return the stored lean curve points for a given session and lap, if present."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT points_json FROM lean_curves
                WHERE session_id = ? AND lap_number = ?
                LIMIT 1
                """,
                (session_id, lap_number),
            )
            row = cursor.fetchone()
            if not row or not row[0]:
                return None
            try:
                return list(json.loads(row[0]))
            except ValueError:
                return None

    def get_best_prior_session_lean_curve_by_datetime(self, date_utc: str, track_name: str) -> Optional[List[float]]:
        """Return lean curve points for fastest lap strictly before given date_utc for track."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT lc.points_json
                FROM lean_curves lc
                JOIN sessions s ON lc.session_id = s.id
                JOIN laps l ON l.session_id = s.id AND l.lap_number = lc.lap_number
                WHERE s.track_name = ? AND s.date_utc < ?
                ORDER BY l.lap_time ASC, s.date_utc ASC
                LIMIT 1
                """,
                (track_name, date_utc),
            )
            row = cursor.fetchone()
            if not row:
                return None
            try:
                return list(json.loads(row[0]))
            except ValueError:
                return None

    def get_best_prior_session_lean_curve(self, session_date: str, track_name: str) -> Optional[List[float]]:
        """Return lean curve points for fastest lap strictly before given session_date for track."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT lc.points_json
                FROM lean_curves lc
                JOIN sessions s ON lc.session_id = s.id
                JOIN laps l ON l.session_id = s.id AND l.lap_number = lc.lap_number
                WHERE s.track_name = ? AND s.session_date < ?
                ORDER BY l.lap_time ASC, s.session_date ASC
                LIMIT 1
                """,
                (track_name, session_date),
            )
            row = cursor.fetchone()
            if not row:
                return None
            try:
                return list(json.loads(row[0]))
            except ValueError:
                return None
            try:
                return list(json.loads(row[0]))
            except ValueError:
                return None

    def get_best_prior_session_curve(self, session_date: str, track_name: str) -> Optional[List[float]]:
        """
        Return the curve points for the fastest lap strictly before the given session date for a track.

        This joins speed_curves to laps/sessions and selects the same lap that would be considered
        the prior-session purple, if a curve exists for it.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT sc.points_json
                FROM speed_curves sc
                JOIN sessions s ON sc.session_id = s.id
                JOIN laps l ON l.session_id = s.id AND l.lap_number = sc.lap_number
                WHERE s.track_name = ? AND s.session_date < ?
                ORDER BY l.lap_time ASC, s.session_date ASC
                LIMIT 1
                """,
                (track_name, session_date),
            )
            row = cursor.fetchone()
            if not row:
                return None
            try:
                return list(json.loads(row[0]))
            except ValueError:
                return None

    def get_best_prior_session_curve_by_datetime(self, date_utc: str, track_name: str) -> Optional[List[float]]:
        """Return curve points for fastest lap strictly before given date_utc for track."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT sc.points_json
                FROM speed_curves sc
                JOIN sessions s ON sc.session_id = s.id
                JOIN laps l ON l.session_id = s.id AND l.lap_number = sc.lap_number
                WHERE s.track_name = ? AND s.date_utc < ?
                ORDER BY l.lap_time ASC, s.date_utc ASC
                LIMIT 1
                """,
                (track_name, date_utc),
            )
            row = cursor.fetchone()
            if not row:
                return None
            try:
                return list(json.loads(row[0]))
            except ValueError:
                return None
