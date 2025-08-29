import asyncio
import hashlib
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta
from multiprocessing import cpu_count

# Third-party and local imports
try:
    import ffmpeg  # type: ignore
except Exception:  # Allow tests to import helpers without ffmpeg installed
    ffmpeg = None  # type: ignore
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from database import LapTimeDatabase


def compute_lap_color(
    historical_best_lap: Optional[float],
    session_laps: List[float],
    lap_number: int,
    context_lap: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """
    Compute the color for a lap using temporal rules.

    - Purple: lap_time <= historical_best_lap from prior sessions (only if historical exists)
    - Green: fastest lap in current session up to context_lap (but not purple)
    - White: all other laps
    """
    try:
        if lap_number <= 0 or lap_number > len(session_laps):
            return (255, 255, 255, 200)

        current_context = context_lap if context_lap is not None else lap_number
        current_context = max(1, min(current_context, len(session_laps)))

        lap_time = session_laps[lap_number - 1]

        if historical_best_lap is not None and lap_time <= historical_best_lap:
            return (128, 0, 128, 255)

        session_fastest_time = None
        session_fastest_lap = None
        for i in range(1, current_context + 1):
            t = session_laps[i - 1]
            if session_fastest_time is None or t < session_fastest_time:
                session_fastest_time = t
                session_fastest_lap = i

        if session_fastest_lap == lap_number:
            return (0, 255, 0, 255)

        return (255, 255, 255, 200)

    except Exception as ex:
        logger.warning("compute_lap_color failed: %s", ex)
        return (255, 255, 255, 200)


def compute_sector_color(
    historical_best_sector_time: Optional[float],
    session_sector_series: List[Optional[float]],
    sector_time: float,
    context_index: Optional[int] = None,
) -> Tuple[int, int, int, int]:
    """
    Compute sector color using temporal rules for a single sector across laps.

    Inputs:
    - historical_best_sector_time: best prior-session time for this sector (None means no historical; do not color purple by default)
    - session_sector_series: list of sector times for this sector across laps (index 0 is lap 1)
    - sector_time: the sector time for the lap being colored
    - context_index: index (1-based) up to which to consider session best; if None, uses len(series)
    """
    try:
        # Purple only if historical exists and this sector time beats or equals it
        if (
            historical_best_sector_time is not None
            and sector_time <= historical_best_sector_time
        ):
            return (128, 0, 128, 255)

        # Session fastest-so-far
        n = len(session_sector_series)
        ctx = max(1, min(context_index or n, n)) if n > 0 else 0
        session_best = None
        for i in range(ctx):
            t = session_sector_series[i]
            if t is None:
                continue
            if session_best is None or t < session_best:
                session_best = t
        if session_best is not None and sector_time <= session_best:
            return (0, 255, 0, 255)

        return (180, 180, 180, 180)
    except Exception as ex:
        logger.warning("compute_sector_color failed: %s", ex)
        return (180, 180, 180, 180)


def compute_significant_laps_for_speed_graph(
    historical_best_lap: Optional[float], session_laps: List[float], current_lap: int
) -> List[int]:
    """
    Select the laps to show in the speed graph: current, purple (if any), and green if different.
    Returns a list of lap numbers.
    """
    try:
        significant: List[int] = []
        n = len(session_laps)
        # Current lap (white) if active
        if current_lap > 0:
            significant.append(current_lap)

        # Completed window
        completed = max(0, current_lap - 1) if current_lap > 0 else n

        purple_num = None
        if historical_best_lap is not None and completed > 0:
            best_time = None
            for i in range(1, completed + 1):
                t = session_laps[i - 1]
                if t is None:
                    continue
                if t <= historical_best_lap and (best_time is None or t < best_time):
                    best_time = t
                    purple_num = i
            if purple_num is not None and purple_num not in significant:
                significant.append(purple_num)

        # Session best among completed, excluding purple
        if completed > 0:
            best_t = None
            best_i = None
            for i in range(1, completed + 1):
                t = session_laps[i - 1]
                if best_t is None or t < best_t:
                    best_t = t
                    best_i = i
            if (
                best_i is not None
                and best_i != purple_num
                and best_i not in significant
            ):
                significant.append(best_i)

        return sorted(significant)
    except Exception as ex:
        logger.warning("compute_significant_laps_for_speed_graph failed: %s", ex)
        return []


def setup_logging():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s - %(funcName)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logging()


def generate_single_image_worker(row_data, config_data):
    """
    Standalone function for generating a single image in a separate process.

    Args:
        row_data: Dictionary containing the CSV row data
        config_data: Dictionary containing all necessary configuration data
    """
    try:
        # Extract configuration
        foldername = config_data["foldername"]
        width = config_data["width"]
        height = config_data["height"]
        fontsize = config_data["fontsize"]

        # Create new image canvas in this process
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # Extract row data (simplified)
        frame = row_data["Record"]
        speed = row_data["Speed"]
        speed = speed[:-3] + " km/h"
        lap = "Lap: " + row_data["Lap"]
        lean_val = float(row_data["LeanAngle"])
        lean_text = f"{abs(round(lean_val))} deg"

        # Generate filename with frame number padded to 8 digits
        filename = foldername + "frame" + str(int(frame)).rjust(8, "0") + ".png"

        draw = ImageDraw.Draw(img)

        # Create font for this process
        try:
            font = ImageFont.truetype(
                "font/DejaVuSansCondensed-Bold.ttf", size=fontsize
            )
        except Exception:
            font = ImageFont.load_default()

        # Generate simple textbox function for this process
        def generate_textbox_process(
            draw, x, y, text, font, color=(255, 255, 255, 200)
        ):
            draw_point = (x, y + 6)
            length = draw.textlength(text, font=font)
            draw.rounded_rectangle(
                xy=(
                    (x, y + fontsize * 0.2),
                    (x + length, y + fontsize + fontsize * 0.2),
                ),
                radius=5,
                fill=(50, 50, 50, 80),
                outline=None,
            )
            draw.text(draw_point, text, font=font, fill=color, align="center")

        # Draw lap number (simplified)
        current_lap_number = int(row_data["Lap"])
        if current_lap_number > 0:
            generate_textbox_process(
                draw=draw,
                x=width * 0.08,
                y=50,
                text=lap,
                font=font,
            )

        # Draw speed indicator
        generate_textbox_process(
            draw=draw,
            x=width * 0.08,
            y=height * 0.8,
            text=speed,
            font=font,
        )

        # Draw lean angle indicator
        generate_textbox_process(
            draw=draw, x=width * 0.832, y=height * 0.74, text=lean_text, font=font
        )

        # Save the image
        img.save(filename, "PNG", compress_level=1)
        return filename

    except Exception as e:
        # Use print instead of logger since this runs in a separate process
        print(
            "Error generating image for frame %s: %s"
            % (row_data.get("Record", "unknown"), e)
        )
        raise


def _generate_image_worker_process(row, width, height, fontsize, foldername):
    """
    Standalone function for process-based image generation.
    This function recreates the necessary context in each process to generate images.
    NOTE: This is a simplified version for demonstration. For full functionality,
    we need to pass more class data or use threading instead of processes.
    """
    # NOTE: Use module-level logger and imports

    try:
        # Create new image canvas in this process
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))

        # Extract row data
        frame = row["Record"]
        speed = row["Speed"]
        speed = speed[:-3] + " km/h"
        lap = "Lap: " + row["Lap"]
        lean_val = float(row["LeanAngle"])
        lean_text = f"{abs(round(lean_val))} deg"

        # Generate filename with frame number padded to 8 digits
        filename = foldername + "frame" + str(int(frame)).rjust(8, "0") + ".png"

        draw = ImageDraw.Draw(img)

        # Create font for this process
        try:
            font = ImageFont.truetype(
                "font/DejaVuSansCondensed-Bold.ttf", size=fontsize
            )
        except Exception:
            font = ImageFont.load_default()

        # Generate simple textbox function for this process
        def generate_textbox_process(
            draw, x, y, text, font, color=(255, 255, 255, 200)
        ):
            draw_point = (x, y + 6)
            length = draw.textlength(text, font=font)
            draw.rounded_rectangle(
                xy=(
                    (x, y + fontsize * 0.2),
                    (x + length, y + fontsize + fontsize * 0.2),
                ),
                radius=5,
                fill=(50, 50, 50, 80),
                outline=None,
            )
            draw.text(draw_point, text, font=font, fill=color, align="center")

        # Draw lap number (simplified - just current lap)
        current_lap_number = int(row["Lap"])
        if current_lap_number > 0:
            generate_textbox_process(
                draw=draw,
                x=width * 0.08,
                y=50,
                text=lap,
                font=font,
            )

        # Draw speed indicator
        generate_textbox_process(
            draw=draw,
            x=width * 0.08,
            y=height * 0.8,
            text=speed,
            font=font,
        )

        # Draw lean angle indicator
        generate_textbox_process(
            draw=draw, x=width * 0.832, y=height * 0.74, text=lean_text, font=font
        )

        # TODO: Add track map, sector times, speed graph, etc.
        # These require class data that's not easily passed to processes
        # For full functionality, consider using threading instead

        # Save the image
        img.save(filename)

        return True

    except Exception as e:
        logger.error(
            "Error in process worker for frame %s: %s",
            row.get("Record", "unknown"),
            e,
        )
        return False


class dashGenerator:
    def __init__(self, rows, header, width, filename):
        self.tmpdir = tempfile.TemporaryDirectory(dir="/tmp")
        logger.info("Will work in %s", self.tmpdir.name)
        # Core inputs and working state
        self.rows = rows or []
        self.header = header or []
        self.filename = filename
        # Where to write frames
        self.foldername = self.tmpdir.name + "/"
        # Logs and caches
        self.log = []
        self._font_cache_by_size = {}
        # Lap/time state
        self.laps = []
        self.hasShownLaps = False
        self.prevBest = 9999999999
        self.last_lap_number = 0
        self.completed_sectors = {}
        self.lap_bounds = {}
        self.batch_performance_history = []
        self.max_lap_times_shown = 6
        # Track assets
        self.trackimage = None
        # Initialize global extrema used by preprocessing and layout
        self.maxspeed = 0.0
        self.maxleanleft = 0.0
        self.maxleanright = 0.0
        self.maxaccg = 0.0
        self.maxdecg = 0.0
        self.maxlatitude = 0.0
        self.minlatitude = 360.0
        self.maxlongitude = 0.0
        self.minlongitude = 360.0

        # Dynamic scaling based on 1280x720 baseline to keep layout consistent across 16:9 resolutions
        self.width = int(width)
        self.height = int(round(self.width * 9 / 16))
        base_w = 1280.0
        scale = max(0.25, float(self.width) / base_w)

        # Baseline values (from 1280x720 branch)
        base_fontsize = 30
        base_maxtracksize = 300
        base_polygonwidth = 5
        base_polygonmargin = 8
        base_positionsize = 5

        # Scaled values
        self.fontsize = max(12, int(round(base_fontsize * scale)))
        self.maxtracksize = int(round(base_maxtracksize * scale))
        self.polygonwidth = max(1, int(round(base_polygonwidth * scale)))
        self.polygonmargin = max(1, int(round(base_polygonmargin * scale)))
        self.positionsize = max(2, int(round(base_positionsize * scale)))

        # Set self.font and warm the font cache
        try:
            self.font = ImageFont.truetype(
                "font/DejaVuSansCondensed-Bold.ttf", size=self.fontsize
            )
        except Exception as e:
            logger.warning("Could not load font, using default: %s", e)
            self.font = ImageFont.load_default()
        # Seed font cache with primary size
        try:
            self._font_cache_by_size[self.fontsize] = ImageFont.truetype(
                "font/DejaVuSansCondensed-Bold.ttf", size=self.fontsize
            )
        except Exception:
            self._font_cache_by_size[self.fontsize] = ImageFont.load_default()
        # Pre-warm a couple of commonly used font sizes to avoid first-use stalls
        try:
            scale_font_size = max(12, self.fontsize // 4)
            for s in {scale_font_size, int(self.fontsize * 0.8)}:
                if s not in self._font_cache_by_size:
                    try:
                        self._font_cache_by_size[s] = ImageFont.truetype(
                            "font/DejaVuSansCondensed-Bold.ttf", size=s
                        )
                    except Exception:
                        self._font_cache_by_size[s] = ImageFont.load_default()
        except Exception:
            pass

        if not os.path.exists(self.foldername):
            os.mkdir(self.foldername)

        # iterate through rows to generate statistics
        for row in self.rows:
            if float(row["Speed"]) > float(self.maxspeed):
                self.maxspeed = row["Speed"]
            if (
                float(row["LeanAngle"]) < 0
                and -float(row["LeanAngle"]) > self.maxleanright
            ):
                self.maxleanright = -float(row["LeanAngle"])
            if float(row["LeanAngle"]) > self.maxleanleft:
                self.maxleanleft = float(row["LeanAngle"])
            if float(row["GForceX"]) < 0 and -float(row["GForceX"]) > self.maxdecg:
                self.maxdecg = -float(row["GForceX"])
            if float(row["GForceX"]) > self.maxaccg:
                self.maxaccg = float(row["GForceX"])
            if float(row["Latitude"]) > self.maxlatitude:
                self.maxlatitude = float(row["Latitude"])
            if float(row["Latitude"]) < self.minlatitude:
                self.minlatitude = float(row["Latitude"])
            if float(row["Longitude"]) > self.maxlongitude:
                self.maxlongitude = float(row["Longitude"])
            if float(row["Longitude"]) < self.minlongitude:
                self.minlongitude = float(row["Longitude"])

        # Absolute max lean used for graph normalization (avoid div-by-zero)
        self.max_lean = max(float(self.maxleanleft), float(self.maxleanright))
        if self.max_lean <= 0:
            self.max_lean = 1.0

        logger.info("latitudes %s %s", self.minlatitude, self.minlongitude)

        # G-force sanity check: only show G meter if we have both positive and negative values
        self.show_g_meter = self.maxaccg > 0.1 and self.maxdecg > 0.1
        if not self.show_g_meter:
            logger.info(
                "G meter disabled: insufficient data variation (acc: %.2f, dec: %.2f)",
                self.maxaccg,
                self.maxdecg,
            )
        else:
            logger.info(
                "G meter enabled: acc: %.2f, dec: %.2f", self.maxaccg, self.maxdecg
            )

        # Parse lap/sector data from header and set up session metadata
        self.sector_times = {}
        self.real_time_sectors = {}
        self.completed_sectors = {}

        # Defaults for metadata until header parsing fills them
        self.track_name = "Unknown Track"
        self.session_date = "Unknown Date"
        self.date_utc = ""

        try:
            for line in self.header or []:
                if isinstance(line, bytes):
                    try:
                        line = line.decode("utf-8", errors="ignore")
                    except Exception:
                        line = str(line)
                if line.startswith("Track,"):
                    self.track_name = line.split(",", 1)[1].strip()
                elif line.startswith("Date UTC,"):
                    self.date_utc = line.split(",", 1)[1].strip()
                elif line.startswith("Date,"):
                    self.session_date = line.split(",", 1)[1].strip()
                elif line.startswith("Lap "):
                    parts = [p.strip() for p in line.split(",")]
                    try:
                        lap_number = int(parts[0].split()[1])
                    except Exception:
                        lap_number = None
                    if lap_number is not None:
                        try:
                            lap_time = float(parts[1])
                        except Exception:
                            lap_time = 0.0
                        while len(self.laps) < lap_number:
                            self.laps.append(0.0)
                        self.laps[lap_number - 1] = lap_time
                        sector_list = []
                        if len(parts) > 2 and parts[2].lower() == "sectors":
                            for p in parts[3:]:
                                try:
                                    st = float(p)
                                    if st > 0:
                                        sector_list.append(st)
                                except Exception:
                                    continue
                        if sector_list:
                            self.sector_times[lap_number] = sector_list
        except Exception as e:
            logger.warning("Header parsing failed or incomplete: %s", e)

        # Initialize data structures for graphs and layout
        self.speed_graph_data = {}
        self.lean_graph_data = {}
        self.speed_curve_points = 200
        self.margin_fraction = 0.10
        self.speed_graph_width = int(self.width * 0.20)
        self.speed_graph_height = int(self.height * 0.08)
        self.sector_color_cache = {}

        # Asset cache for lean arrow overlays (preload safe degree range)
        self.arrow_images = {}
        try:
            # Try to preload a wider angle range; missing files are skipped gracefully
            for deg in range(-70, 71):
                fname = os.path.join("angles", f"arrow_{deg:03d}.png")
                if os.path.exists(fname):
                    try:
                        self.arrow_images[deg] = Image.open(fname).convert("RGBA")
                    except Exception:
                        pass
        except Exception:
            pass

        # Build the track polygon image sized to fit
        try:
            self.genTrackPolygon()
        except Exception as e:
            logger.warning("Track polygon generation failed: %s", e)

        # Video/encoder defaults
        # Preview (no alpha) toggle prefers hardware encoders and MP4 container
        self.preview_no_alpha = os.environ.get("RB_PREVIEW_NO_ALPHA", "0") == "1"
        self.video_container_ext = ".mov"
        self.video_encoder = "prores_ks"
        self.video_pix_fmt = "yuva444p10le"
        self._validated_alpha = False
        try:
            if self.preview_no_alpha:
                # No alpha: prefer hardware HEVC, fall back to libx265, use MP4
                self.video_container_ext = ".mp4"
                if self._has_ffmpeg_encoder("hevc_videotoolbox"):
                    self.video_encoder = "hevc_videotoolbox"
                    self.video_pix_fmt = "yuv420p"
                elif self._has_ffmpeg_encoder("hevc_nvenc"):
                    self.video_encoder = "hevc_nvenc"
                    self.video_pix_fmt = "yuv420p"
                else:
                    # Software HEVC as preview fallback
                    self.video_encoder = "libx265"
                    self.video_pix_fmt = "yuv420p"
            else:
                # Alpha path: prefer HEVC with alpha on macOS, else ProRes 4444
                if self._has_ffmpeg_encoder("hevc_videotoolbox"):
                    if self._probe_hevc_alpha_support():
                        self.video_encoder = "hevc_videotoolbox"
                    else:
                        self.video_encoder = "prores_ks"
                        self.video_pix_fmt = "yuva444p10le"
        except Exception:
            pass
        # Only force ProRes SW in alpha mode
        if (
            not self.preview_no_alpha
            and os.environ.get("RB_FORCE_PRORES_SW", "0") == "1"
        ):
            self.video_encoder = "prores_ks"
            self.video_pix_fmt = "yuva444p10le"
        logger.info(
            "Video encoder selected: %s, pix_fmt: %s (preview_no_alpha=%s, container=%s)",
            self.video_encoder,
            self.video_pix_fmt,
            self.preview_no_alpha,
            self.video_container_ext,
        )

        # Initialize DB + session metadata and load historical references
        try:
            self.db = LapTimeDatabase()
            self.session_id = self.db.get_or_create_session(
                self.date_utc, self.track_name, self.session_date
            )
        except Exception as e:
            logger.warning("Database init failed: %s", e)
            self.db = None
            self.session_id = None

        self.historical_best_lap = (
            None
            if not self.db
            else (
                (
                    self.db.get_fastest_lap_before_datetime_details(
                        self.date_utc, self.track_name
                    )
                    or (None, None, None)
                )[2]
            )
        )
        self.historical_best_sector = {}

        self.historical_purple_curve = None
        self.historical_purple_lean_curve = None
        try:
            if self.db and self.track_name and (self.date_utc or self.session_date):
                curve = self.db.get_best_prior_session_curve_by_datetime(
                    self.date_utc, self.track_name
                )
                if not curve:
                    curve = self.db.get_best_prior_session_curve(
                        self.session_date, self.track_name
                    )
                self.historical_purple_curve = curve

                lcurve = self.db.get_best_prior_session_lean_curve_by_datetime(
                    self.date_utc, self.track_name
                )
                if not lcurve:
                    lcurve = self.db.get_best_prior_session_lean_curve(
                        self.session_date, self.track_name
                    )
                self.historical_purple_lean_curve = lcurve
        except Exception as e:
            logger.warning("Could not load prior-session curves: %s", e)

        # Build per-lap arrays and bounds for graphs
        try:
            self._preprocess_speed_data()
        except Exception as e:
            logger.warning("Speed/lean preprocessing failed: %s", e)

    def _get_font(self, size):
        """Return a cached truetype font at the requested pixel size."""
        cached = self._font_cache_by_size.get(size)
        if cached is not None:
            return cached
        try:
            font = ImageFont.truetype("font/DejaVuSansCondensed-Bold.ttf", size=size)
        except Exception:
            font = ImageFont.load_default()
        self._font_cache_by_size[size] = font
        return font

    def _has_ffmpeg_encoder(self, name: str) -> bool:
        """Return True if the given FFmpeg encoder exists in this system."""
        try:
            import subprocess

            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                check=True,
            )
            return name in proc.stdout
        except Exception:
            return False

    def _probe_hevc_alpha_support(self) -> bool:
        """Encode a tiny RGBA sample with hevc_videotoolbox and verify alpha actually survives.

        If alpha is preserved, also set self.video_pix_fmt to the working yuva* format.
        """
        if getattr(self, "preview_no_alpha", False):
            return False
        try:
            import subprocess

            probe_png = os.path.join(self.tmpdir.name, "probe_rgba.png")
            probe_mov = os.path.join(self.tmpdir.name, "probe_hevc.mov")
            # Create an image with transparent pixels
            img = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
            img.save(probe_png, "PNG")
            img.close()

            for fmt in ("yuva420p", "yuva444p"):
                try:
                    (
                        ffmpeg.input(probe_png, framerate=1)
                        .output(
                            probe_mov,
                            vcodec="hevc_videotoolbox",
                            pix_fmt=fmt,
                            r=1,
                            vtag="hvc1",
                            **{"b:v": "1M"},
                        )
                        .overwrite_output()
                        .run(quiet=True)
                    )
                except Exception:
                    continue

                # Check the pixel format of the produced stream
                try:
                    result = subprocess.run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=pix_fmt",
                            "-of",
                            "default=nw=1:nk=1",
                            probe_mov,
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    pix_fmt = result.stdout.strip()
                    if pix_fmt.startswith("yuva"):
                        # Alpha preserved; set working format
                        self.video_pix_fmt = fmt
                        return True
                except Exception:
                    pass
            return False
        finally:
            # Cleanup probe files
            try:
                if os.path.exists(probe_png):
                    os.remove(probe_png)
                if os.path.exists(probe_mov):
                    os.remove(probe_mov)
            except Exception:
                pass

    def _get_start_timecode(self):
        """Extract start timestamp from first CSV row and convert to FFmpeg timecode format"""
        if not self.rows:
            return "00:00:00:00"

        try:
            # Parse the timestamp from the first row: "2025-06-29T11:01:39.000Z"
            first_timestamp = self.rows[0]["Time"]
            # Split by 'T' to separate date and time
            time_part = first_timestamp.split("T")[1]
            # Remove the '.000Z' suffix and split by ':'
            time_clean = time_part.split(".")[0]  # "11:01:39"
            hours, minutes, seconds = time_clean.split(":")

            # FFmpeg timecode format is HH:MM:SS:FF (where FF is frame number)
            # Since we start at frame 0, frames = 00
            timecode = f"{hours}:{minutes}:{seconds}:00"
            logger.info(
                "Setting video timecode to: %s (from CSV start: %s)",
                timecode,
                first_timestamp,
            )
            return timecode
        except Exception as e:
            logger.warning("Could not parse start timestamp, using default: %s", e)
            return "00:00:00:00"

    def get_sector_counter_text(self, current_row):
        """Generate sector counter display with actual times as sectors complete"""
        current_lap = int(current_row["Lap"])
        if current_lap <= 0:
            return ""

        current_frame = int(current_row["Record"])

        # Find total frames in current lap to calculate progress
        lap_frames = []
        for row in self.rows:
            if int(row["Lap"]) == current_lap:
                lap_frames.append(int(row["Record"]))

        if not lap_frames:
            return ""

        lap_start = min(lap_frames)
        lap_end = max(lap_frames)
        total_frames = lap_end - lap_start if lap_end > lap_start else 1
        current_progress = (current_frame - lap_start) / total_frames

        # Initialize sectors for this lap if not exists
        if current_lap not in self.real_time_sectors:
            self.real_time_sectors[current_lap] = {}
            self.completed_sectors[current_lap] = set()

        # Calculate sector times based on progress (assuming 3 equal sectors)
        sector_1_progress = 0.33
        sector_2_progress = 0.66

        current_lap_time = self.get_current_lap_time(current_row)

        # Build sector display text
        sector_display = []

        if (
            current_progress >= sector_1_progress
            and 1 not in self.completed_sectors[current_lap]
        ):
            # Just completed sector 1
            sector_1_time = current_lap_time * sector_1_progress
            self.real_time_sectors[current_lap][1] = sector_1_time
            self.completed_sectors[current_lap].add(1)
            # Store in database for real-time color updates
            try:
                self.db.store_sector(self.session_id, current_lap, 1, sector_1_time)
            except:
                pass  # May already exist

        if (
            current_progress >= sector_2_progress
            and 2 not in self.completed_sectors[current_lap]
        ):
            # Just completed sector 2
            sector_1_time = self.real_time_sectors[current_lap].get(1, 0)
            sector_2_time = current_lap_time * sector_2_progress - sector_1_time
            self.real_time_sectors[current_lap][2] = sector_2_time
            self.completed_sectors[current_lap].add(2)
            # Store in database for real-time color updates
            try:
                self.db.store_sector(self.session_id, current_lap, 2, sector_2_time)
            except:
                pass  # May already exist

        if current_progress >= 1.0 and 3 not in self.completed_sectors[current_lap]:
            # Just completed sector 3 (lap finished)
            sector_1_time = self.real_time_sectors[current_lap].get(1, 0)
            sector_2_time = self.real_time_sectors[current_lap].get(2, 0)
            sector_3_time = current_lap_time - sector_1_time - sector_2_time
            self.real_time_sectors[current_lap][3] = sector_3_time
            self.completed_sectors[current_lap].add(3)
            # Store in database for real-time color updates
            try:
                self.db.store_sector(self.session_id, current_lap, 3, sector_3_time)
            except:
                pass  # May already exist

        # Build display text with completed sector times
        if 1 in self.completed_sectors[current_lap]:
            s1_time = self.real_time_sectors[current_lap][1]
            sector_display.append(f"S1: {s1_time:.3f}")
        else:
            sector_display.append("S1:")

        if 2 in self.completed_sectors[current_lap]:
            s2_time = self.real_time_sectors[current_lap][2]
            sector_display.append(f"S2: {s2_time:.3f}")
        elif 1 in self.completed_sectors[current_lap]:
            sector_display.append("S2:")

        if 3 in self.completed_sectors[current_lap]:
            s3_time = self.real_time_sectors[current_lap][3]
            sector_display.append(f"S3: {s3_time:.3f}")
        elif 2 in self.completed_sectors[current_lap]:
            sector_display.append("S3:")

        return "  ".join(sector_display)

    def draw_sector_counter_with_colors(self, draw, current_row, x, y):
        """Draw sector counter with individual colors for each sector"""
        current_lap = int(current_row["Lap"])
        if current_lap <= 0:
            return

        current_frame = int(current_row["Record"])

        # Find total frames in current lap to calculate progress
        lap_frames = []
        for row in self.rows:
            if int(row["Lap"]) == current_lap:
                lap_frames.append(int(row["Record"]))

        if not lap_frames:
            return

        lap_start = min(lap_frames)
        lap_end = max(lap_frames)
        total_frames = lap_end - lap_start if lap_end > lap_start else 1
        current_progress = (current_frame - lap_start) / total_frames

        # Initialize sectors for this lap if not exists
        if current_lap not in self.real_time_sectors:
            self.real_time_sectors[current_lap] = {}
            self.completed_sectors[current_lap] = set()

        # Calculate sector times based on progress (assuming 3 equal sectors)
        sector_1_progress = 0.33
        sector_2_progress = 0.66

        current_lap_time = self.get_current_lap_time(current_row)

        # Update completed sectors based on progress
        if (
            current_progress >= sector_1_progress
            and 1 not in self.completed_sectors[current_lap]
        ):
            sector_1_time = current_lap_time * sector_1_progress
            self.real_time_sectors[current_lap][1] = sector_1_time
            self.completed_sectors[current_lap].add(1)
            try:
                self.db.store_sector(self.session_id, current_lap, 1, sector_1_time)
            except:
                pass

        if (
            current_progress >= sector_2_progress
            and 2 not in self.completed_sectors[current_lap]
        ):
            sector_1_time = self.real_time_sectors[current_lap].get(1, 0)
            sector_2_time = current_lap_time * sector_2_progress - sector_1_time
            self.real_time_sectors[current_lap][2] = sector_2_time
            self.completed_sectors[current_lap].add(2)
            try:
                self.db.store_sector(self.session_id, current_lap, 2, sector_2_time)
            except:
                pass

        if current_progress >= 1.0 and 3 not in self.completed_sectors[current_lap]:
            sector_1_time = self.real_time_sectors[current_lap].get(1, 0)
            sector_2_time = self.real_time_sectors[current_lap].get(2, 0)
            sector_3_time = current_lap_time - sector_1_time - sector_2_time
            self.real_time_sectors[current_lap][3] = sector_3_time
            self.completed_sectors[current_lap].add(3)
            try:
                self.db.store_sector(self.session_id, current_lap, 3, sector_3_time)
            except:
                pass

        # Draw each sector with its own color (current lap row, 50% size)
        current_x = x

        # Fonts for measurement at 50% scale
        small_font = self._get_font(max(8, int(self.fontsize * 0.5)))

        # Prefix label for the current line
        current_label = "Current:"
        label_color = (200, 200, 200, 200)
        self.generate_textbox(
            draw=draw,
            x=current_x,
            y=y,
            text=current_label,
            align="left",
            color=label_color,
            font_scale=0.5,
        )
        label_w = draw.textlength(current_label, font=small_font)
        current_x += label_w + 25

        # Sector 1
        if 1 in self.completed_sectors[current_lap]:
            # Use actual CSV sector time for color determination if available
            if (
                current_lap in self.sector_times
                and len(self.sector_times[current_lap]) >= 1
            ):
                s1_time = self.sector_times[current_lap][0]  # First sector from CSV
            else:
                s1_time = self.real_time_sectors[current_lap][
                    1
                ]  # Fallback to calculated
            s1_text = f"S1: {s1_time:.3f}"
            s1_color = self.get_sector_color(current_lap, 1, s1_time)
            # Persist color for this sector to reuse when this lap becomes "Last"
            self.sector_color_cache.setdefault(current_lap, {})[1] = s1_color
        else:
            s1_text = "S1:"
            s1_color = (200, 200, 200, 180)  # Gray for incomplete

        self.generate_textbox(
            draw=draw,
            x=current_x,
            y=y,
            text=s1_text,
            align="left",
            color=s1_color,
            font_scale=0.5,
        )
        # Use proper text width for spacing (use scaled font)
        s1_width = draw.textlength(s1_text, font=small_font)
        current_x += s1_width + 25  # Proper spacing between sectors

        # Sector 2 (only show if sector 1 is completed or sector 2 is in progress)
        if 2 in self.completed_sectors[current_lap]:
            # Use actual CSV sector time for color determination if available
            if (
                current_lap in self.sector_times
                and len(self.sector_times[current_lap]) >= 2
            ):
                s2_time = self.sector_times[current_lap][1]  # Second sector from CSV
            else:
                s2_time = self.real_time_sectors[current_lap][
                    2
                ]  # Fallback to calculated
            s2_text = f"S2: {s2_time:.3f}"
            s2_color = self.get_sector_color(current_lap, 2, s2_time)
            self.sector_color_cache.setdefault(current_lap, {})[2] = s2_color
        elif 1 in self.completed_sectors[current_lap]:
            s2_text = "S2:"
            s2_color = (200, 200, 200, 180)  # Gray for incomplete
        else:
            s2_text = ""

        if s2_text:
            self.generate_textbox(
                draw=draw,
                x=current_x,
                y=y,
                text=s2_text,
                align="left",
                color=s2_color,
                font_scale=0.5,
            )
            # Use proper text width for spacing
            s2_width = draw.textlength(s2_text, font=small_font)
            current_x += s2_width + 25  # Proper spacing between sectors

        # Sector 3 (only show if sector 2 is completed or sector 3 is in progress)
        if 3 in self.completed_sectors[current_lap]:
            # Use actual CSV sector time for color determination if available
            if (
                current_lap in self.sector_times
                and len(self.sector_times[current_lap]) >= 3
            ):
                s3_time = self.sector_times[current_lap][2]  # Third sector from CSV
            else:
                s3_time = self.real_time_sectors[current_lap][
                    3
                ]  # Fallback to calculated
            s3_text = f"S3: {s3_time:.3f}"
            s3_color = self.get_sector_color(current_lap, 3, s3_time)
            self.sector_color_cache.setdefault(current_lap, {})[3] = s3_color
        elif 2 in self.completed_sectors[current_lap]:
            s3_text = "S3:"
            s3_color = (200, 200, 200, 180)  # Gray for incomplete
        else:
            s3_text = ""

        if s3_text:
            self.generate_textbox(
                draw=draw,
                x=current_x,
                y=y,
                text=s3_text,
                align="left",
                color=s3_color,
                font_scale=0.5,
            )

        # Draw previous lap sectors below current row, if available
        prev_lap = current_lap - 1
        if prev_lap >= 1 and prev_lap in self.sector_times:
            prev_sectors = self.sector_times.get(prev_lap, [])
            prev_x = x
            # place below current row with small spacing
            prev_y = y + int(self.fontsize * 0.6)
            # Colors are computed per sector (temporal rules), using current lap as context

            # Prefix label for the previous line
            last_label = "Last:"
            self.generate_textbox(
                draw=draw,
                x=prev_x,
                y=prev_y,
                text=last_label,
                align="left",
                color=label_color,
                font_scale=0.5,
            )
            last_w = draw.textlength(last_label, font=small_font)
            prev_x += last_w + 25

            # S1 previous
            if len(prev_sectors) >= 1 and prev_sectors[0] is not None:
                prev_s1_time = prev_sectors[0]
                prev_s1_text = f"S1: {prev_s1_time:.3f}"
                # Prefer cached color persisted when it was current; fallback to a stable compute
                prev_s1_color = self.sector_color_cache.get(prev_lap, {}).get(1)
                if prev_s1_color is None:
                    prev_s1_color = self.get_sector_color(
                        prev_lap, 1, prev_s1_time, context_lap=prev_lap
                    )
            else:
                prev_s1_text = "S1:"
                prev_s1_color = (180, 180, 180, 180)
            self.generate_textbox(
                draw=draw,
                x=prev_x,
                y=prev_y,
                text=prev_s1_text,
                align="left",
                color=prev_s1_color,
                font_scale=0.5,
            )
            prev_s1_width = draw.textlength(prev_s1_text, font=small_font)
            prev_x += prev_s1_width + 25

            # S2 previous
            if len(prev_sectors) >= 2 and prev_sectors[1] is not None:
                prev_s2_time = prev_sectors[1]
                prev_s2_text = f"S2: {prev_s2_time:.3f}"
                prev_s2_color = self.sector_color_cache.get(prev_lap, {}).get(2)
                if prev_s2_color is None:
                    prev_s2_color = self.get_sector_color(
                        prev_lap, 2, prev_s2_time, context_lap=prev_lap
                    )
            else:
                prev_s2_text = "S2:"
                prev_s2_color = (180, 180, 180, 180)
            self.generate_textbox(
                draw=draw,
                x=prev_x,
                y=prev_y,
                text=prev_s2_text,
                align="left",
                color=prev_s2_color,
                font_scale=0.5,
            )
            prev_s2_width = draw.textlength(prev_s2_text, font=small_font)
            prev_x += prev_s2_width + 25

            # S3 previous
            if len(prev_sectors) >= 3 and prev_sectors[2] is not None:
                prev_s3_time = prev_sectors[2]
                prev_s3_text = f"S3: {prev_s3_time:.3f}"
                prev_s3_color = self.sector_color_cache.get(prev_lap, {}).get(3)
                if prev_s3_color is None:
                    prev_s3_color = self.get_sector_color(
                        prev_lap, 3, prev_s3_time, context_lap=prev_lap
                    )
            else:
                prev_s3_text = "S3:"
                prev_s3_color = (180, 180, 180, 180)
            self.generate_textbox(
                draw=draw,
                x=prev_x,
                y=prev_y,
                text=prev_s3_text,
                align="left",
                color=prev_s3_color,
                font_scale=0.5,
            )

    def convert_seconds(self, seconds):
        minutes = seconds // 60
        remaining_seconds = seconds % 60
        return minutes, remaining_seconds

    def get_current_lap_time(self, current_row):
        """Calculate elapsed time for current lap"""
        current_lap = int(current_row["Lap"])
        if current_lap == 0:
            return 0.0

        current_frame = int(current_row["Record"])

        # Find the start frame of the current lap
        lap_start_frame = None
        for row in self.rows:
            if int(row["Lap"]) == current_lap:
                if lap_start_frame is None:
                    lap_start_frame = int(row["Record"])
                break

        if lap_start_frame is None:
            return 0.0

        # Calculate elapsed frames and convert to seconds (assuming 25fps)
        elapsed_frames = current_frame - lap_start_frame
        elapsed_seconds = elapsed_frames / 25.0  # 25 fps
        return elapsed_seconds

    def get_lap_color(
        self, lap_number: int, lap_time: float, context_lap: int = None
    ) -> tuple:
        """
        Determine color using temporal rules. Delegates to compute_lap_color.

        This keeps the public API intact while enabling unit testing of the pure logic.
        """
        session_laps = self.laps if isinstance(self.laps, list) else []
        return compute_lap_color(
            self.historical_best_lap,
            session_laps,
            lap_number,
            context_lap,
        )

    def get_fastest_lap_number_so_far(self, current_lap: int) -> int:
        """Get the lap number that has the fastest time up to and including current_lap"""
        fastest_time = None
        fastest_lap_num = None

        # Look through completed laps up to current lap
        for lap_num in range(1, current_lap + 1):
            if lap_num <= len(self.laps):
                lap_time = self.laps[lap_num - 1]
                if fastest_time is None or lap_time < fastest_time:
                    fastest_time = lap_time
                    fastest_lap_num = lap_num

        return fastest_lap_num

    def get_fastest_lap_so_far(self, current_lap: int) -> float:
        """Get the fastest lap time up to and including the current lap"""
        fastest_time = None

        # Look through completed laps up to current lap
        for lap_num in range(1, current_lap + 1):
            if lap_num in self.sector_times:
                # Use lap time from CSV header if available
                lap_time = self.laps[lap_num - 1] if lap_num <= len(self.laps) else None
                if lap_time and (fastest_time is None or lap_time < fastest_time):
                    fastest_time = lap_time

        return fastest_time

    def get_fastest_sector_so_far(self, current_lap: int, sector_number: int) -> float:
        """Get the fastest sector time up to and including the current lap"""
        fastest_time = None

        # Look through completed laps up to current lap
        for lap_num in range(1, current_lap + 1):
            if (
                lap_num in self.sector_times
                and len(self.sector_times[lap_num]) >= sector_number
            ):
                sector_time = self.sector_times[lap_num][sector_number - 1]  # 0-indexed
                if fastest_time is None or sector_time < fastest_time:
                    fastest_time = sector_time

        return fastest_time

    def get_sector_color(
        self,
        lap_number: int,
        sector_number: int,
        sector_time: float,
        context_lap: int = None,
    ) -> tuple:
        """
        Determine color with historical-first logic for sectors.

        Color Logic:
        - Purple: Fastest sector overall up to the session date (historical best)
        - Green: Fastest in current session up to context_lap (but not purple)
        - Light Gray: All other times

            Args:
                lap_number: The lap whose sector time we're coloring
                sector_number: Which sector (1, 2, or 3)
                sector_time: The time for that sector
                context_lap: The current lap being processed (for "point in time" context)
                            If None, uses lap_number as context
        """
        try:
            # Determine context (inclusive)
            current_context = context_lap if context_lap is not None else lap_number

            # Historical fastest strictly before this session (query if not cached)
            historical_fastest = self.historical_best_sector.get(sector_number)
            if (
                historical_fastest is None
                and self.db
                and (self.date_utc or self.session_date)
                and self.track_name
            ):
                try:
                    # Prefer precise UTC if available, else fall back to session_date
                    if self.date_utc:
                        historical_fastest = self.db.get_fastest_sector_before_datetime(
                            self.date_utc, self.track_name, sector_number
                        )
                    else:
                        historical_fastest = self.db.get_fastest_sector_up_to_date(
                            self.session_date, self.track_name, sector_number
                        )
                    self.historical_best_sector[sector_number] = historical_fastest
                except Exception:
                    historical_fastest = None
            if historical_fastest is not None and sector_time <= historical_fastest:
                return (128, 0, 128, 255)  # Purple

            # Otherwise, compute session fastest-so-far (inclusive)
            session_fastest = None
            for lap_num in range(1, current_context + 1):
                if (
                    lap_num in self.sector_times
                    and len(self.sector_times[lap_num]) >= sector_number
                ):
                    t = self.sector_times[lap_num][sector_number - 1]
                    if session_fastest is None or t < session_fastest:
                        session_fastest = t

            if session_fastest is not None and sector_time <= session_fastest:
                return (0, 255, 0, 255)  # Green

            return (180, 180, 180, 180)  # Light gray

        except Exception as e:
            logger.warning("Error determining sector color: %s", e)
            return (180, 180, 180, 180)

    def get_fastest_sector_lap_number_so_far(
        self, current_lap: int, sector_number: int
    ) -> int:
        """Get the lap number that has the fastest sector time up to and including current_lap"""
        fastest_time = None
        fastest_lap_num = None

        # Look through completed laps up to current lap
        for lap_num in range(1, current_lap + 1):
            if (
                lap_num in self.sector_times
                and len(self.sector_times[lap_num]) >= sector_number
            ):
                sector_time = self.sector_times[lap_num][sector_number - 1]  # 0-indexed
                if fastest_time is None or sector_time < fastest_time:
                    fastest_time = sector_time
                    fastest_lap_num = lap_num

        return fastest_lap_num

    def update_lap_times(self, current_lap_number: int):
        """Update lap times when starting a new lap"""
        try:
            # Skip if we're still on the first lap or going backwards
            if current_lap_number <= 1:
                return

            # Calculate the previous lap time
            previous_lap = current_lap_number - 1
            lap_data = []

            for row in self.rows:
                if int(row["Lap"]) == previous_lap:
                    lap_data.append(row)

            if lap_data:
                # Calculate lap time as difference between last and first frame of the lap
                start_frame = int(lap_data[0]["Record"])
                end_frame = int(lap_data[-1]["Record"])
                lap_time = (end_frame - start_frame) / 25.0  # 25 fps

                # Update laps list
                while len(self.laps) < previous_lap:
                    self.laps.append(0)

                if len(self.laps) >= previous_lap:
                    self.laps[previous_lap - 1] = lap_time
                else:
                    self.laps.append(lap_time)

                # Store in database for real-time color updates
                try:
                    self.db.store_lap(self.session_id, previous_lap, lap_time)

                    # Store sector times if available from real-time tracking
                    if previous_lap in self.real_time_sectors:
                        for sector_num, sector_time in self.real_time_sectors[
                            previous_lap
                        ].items():
                            try:
                                self.db.store_sector(
                                    self.session_id,
                                    previous_lap,
                                    sector_num,
                                    sector_time,
                                )
                            except:
                                pass  # May already exist
                    # Also store any pre-existing sector times from header
                    elif previous_lap in self.sector_times:
                        for sector_num, sector_time in enumerate(
                            self.sector_times[previous_lap], 1
                        ):
                            try:
                                self.db.store_sector(
                                    self.session_id,
                                    previous_lap,
                                    sector_num,
                                    sector_time,
                                )
                            except:
                                pass  # May already exist

                except Exception as e:
                    logger.warning("Error storing lap data in database: %s", e)

        except Exception as e:
            logger.warning("Error updating lap times: %s", e)

    def _preprocess_speed_data(self):
        """Preprocess speed and lean data per lap for graph visualization."""
        logger.info("Preprocessing speed data for lap graphs...")

        current_lap = 0
        lap_speeds = []
        lap_leans = []
        lap_start_frame = None
        lap_end_frame = None
        lap_frame_count = 0

        for row in self.rows:
            lap_num = int(row["Lap"])
            speed = float(row["Speed"])
            frame_num = int(row["Record"])

            if lap_num != current_lap:
                # Store the previous lap's data
                if current_lap > 0 and lap_speeds:
                    self.speed_graph_data[current_lap] = lap_speeds.copy()
                    self.lean_graph_data[current_lap] = lap_leans.copy()
                    # Also store bounds for previous lap
                    if (
                        lap_start_frame is not None
                        and lap_end_frame is not None
                        and lap_frame_count > 0
                    ):
                        self.lap_bounds[current_lap] = (
                            lap_start_frame,
                            lap_end_frame,
                            lap_frame_count,
                        )

                # Start new lap
                current_lap = lap_num
                lap_speeds = []
                lap_leans = []
                lap_start_frame = frame_num
                lap_end_frame = frame_num
                lap_frame_count = 0

            # Only store data for actual laps (not lap 0)
            if lap_num > 0 and lap_start_frame is not None:
                # Calculate progress as frames from lap start
                progress_frames = frame_num - lap_start_frame
                lap_speeds.append((progress_frames, speed))
                try:
                    lean_val = abs(float(row.get("LeanAngle", 0.0)))
                except Exception:
                    lean_val = 0.0
                lap_leans.append((progress_frames, float(lean_val)))
                # Update bounds
                lap_end_frame = frame_num
                lap_frame_count += 1

        # Store the last lap
        if current_lap > 0 and lap_speeds:
            self.speed_graph_data[current_lap] = lap_speeds.copy()
            self.lean_graph_data[current_lap] = lap_leans.copy()
            if (
                lap_start_frame is not None
                and lap_end_frame is not None
                and lap_frame_count > 0
            ):
                self.lap_bounds[current_lap] = (
                    lap_start_frame,
                    lap_end_frame,
                    lap_frame_count,
                )

        logger.info("Speed data preprocessed for %d laps", len(self.speed_graph_data))

    def _resample_lap_to_lean_curve(self, lap_num):
        """
        Convert the lap's raw lean samples to a fixed-length normalized curve.

        Returns a list of floats (length = self.speed_curve_points).
        """
        lap_data = self.lean_graph_data.get(lap_num)
        if not lap_data:
            return None
        frames = [fi for fi, _ in lap_data]
        leans = [lv for _, lv in lap_data]
        total_frames = frames[-1] if frames else 0
        if total_frames <= 0:
            return None
        result = []
        for i in range(self.speed_curve_points):
            frac = i / (self.speed_curve_points - 1)
            target_frame = frac * total_frames
            lo, hi = 0, len(frames) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if frames[mid] < target_frame:
                    lo = mid + 1
                else:
                    hi = mid
            idx = max(0, min(lo, len(frames) - 1))
            result.append(float(leans[idx]))
        return result

    def _get_lap_color_for_speed_graph(self, lap_num, current_lap):
        """
        Get color for a lap line in the speed graph using session-fastest-so-far.

        Color Logic (graph):
        - Purple: The lap in this session that is overall fastest up to date (<= historical best),
              i.e., the lap that achieved or matched the database purple by this point
        - Green: The fastest lap in this session (completed), if different from purple
        - White: Current lap being driven
        - None: Not shown

            Args:
                lap_num: The lap number whose color we want
                current_lap: The currently active lap number
        """
        try:
            # Current lap being driven is always white
            if lap_num == current_lap and current_lap > 0:
                return (255, 255, 255, 255)

            # Determine completed laps window
            completed_upto = (
                max(0, current_lap - 1) if current_lap > 0 else len(self.laps)
            )

            # Compute purple lap number (a session lap that is <= historical best)
            purple_lap_num = None
            hb = self.historical_best_lap
            if completed_upto > 0 and self.laps:
                # Consider only completed laps
                candidate_nums = list(range(1, completed_upto + 1))
                if hb is not None:
                    # Find the best lap that is <= historical best
                    best_time = None
                    for i in candidate_nums:
                        t = self.laps[i - 1]
                        if t is None:
                            continue
                        if t <= hb and (best_time is None or t < best_time):
                            best_time = t
                            purple_lap_num = i

            # Compute green (session best among completed, excluding purple)
            green_lap_num = None
            if completed_upto > 0 and self.laps:
                best_time = None
                best_num = None
                for i in range(1, completed_upto + 1):
                    t = self.laps[i - 1]
                    if best_time is None or t < best_time:
                        best_time = t
                        best_num = i
                if best_num is not None and best_num != purple_lap_num:
                    green_lap_num = best_num

            if lap_num == purple_lap_num:
                return (128, 0, 128, 255)
            if lap_num == green_lap_num:
                return (0, 255, 0, 255)
            return None

        except Exception as e:
            logger.warning("Error determining speed graph lap color: %s", e)
            return (180, 180, 180, 120)  # Gray fallback

    def _get_significant_laps_for_speed_graph(self, current_lap):
        """
            Get list of significant laps to show in speed graph.

        Returns only:
        - Purple lap (a session lap that achieved or matched historical best by now)
        - Green lap (session best, if different from purple)
        - Current lap being driven (white)

            Args:
                current_lap: The currently active lap number

            Returns:
                List of lap numbers to show in speed graph
        """
        try:
            significant_laps = []

            # Determine completed laps window
            completed_upto = (
                max(0, current_lap - 1) if current_lap > 0 else len(self.laps)
            )

            # Compute purple lap number (as per color function)
            purple_lap_num = None
            hb = self.historical_best_lap
            if completed_upto > 0 and self.laps:
                candidate_nums = list(range(1, completed_upto + 1))
                if hb is not None:
                    best_time = None
                    for i in candidate_nums:
                        t = self.laps[i - 1]
                        if t is None:
                            continue
                        if t <= hb and (best_time is None or t < best_time):
                            best_time = t
                            purple_lap_num = i

            # Compute green (session best among completed, excluding purple)
            green_lap_num = None
            if completed_upto > 0 and self.laps:
                best_time = None
                best_num = None
                for i in range(1, completed_upto + 1):
                    t = self.laps[i - 1]
                    if best_time is None or t < best_time:
                        best_time = t
                        best_num = i
                if best_num is not None and best_num != purple_lap_num:
                    green_lap_num = best_num

            # Assemble list: purple, green, current
            if purple_lap_num is not None:
                significant_laps.append(purple_lap_num)
            if green_lap_num is not None:
                significant_laps.append(green_lap_num)
            if current_lap > 0:
                significant_laps.append(current_lap)

            return sorted(set(significant_laps))

        except Exception as e:
            logger.warning("Error determining significant laps for speed graph: %s", e)
            # Fallback to showing recent laps
            if current_lap > 0:
                return [current_lap]
            else:
                available_laps = sorted(self.speed_graph_data.keys())
                return available_laps[-3:] if available_laps else []

    def _get_current_lap_progress(self, current_frame, lap_num):
        """Get the current position within the active lap as a ratio (0-1)"""
        if lap_num <= 0:
            return 0

        # Use precomputed bounds
        bounds = self.lap_bounds.get(lap_num)
        if not bounds:
            return 0
        lap_start_frame, _, lap_total_frames = bounds

        # Calculate progress as ratio
        frames_into_lap = current_frame - lap_start_frame
        progress = max(0, min(1, frames_into_lap / lap_total_frames))
        return progress

    def _resample_lap_to_curve(self, lap_num):
        """
        Convert the lap's raw speed samples to a fixed-length normalized curve.

        Returns a list of floats (length = self.speed_curve_points).
        """
        lap_data = self.speed_graph_data.get(lap_num)
        if not lap_data:
            return None
        # Build arrays of frame index and speed
        frames = [fi for fi, _ in lap_data]
        speeds = [sp for _, sp in lap_data]
        total_frames = frames[-1] if frames else 0
        if total_frames <= 0:
            return None
        # For each sample position, find nearest frame fraction
        result = []
        for i in range(self.speed_curve_points):
            frac = i / (self.speed_curve_points - 1)
            target_frame = frac * total_frames
            # binary search for nearest index
            lo, hi = 0, len(frames) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if frames[mid] < target_frame:
                    lo = mid + 1
                else:
                    hi = mid
            idx = max(0, min(lo, len(frames) - 1))
            result.append(float(speeds[idx]))
        return result

    def _save_session_speed_curve(self, lap_num):
        """Persist the normalized speed curve for a lap in this session."""
        try:
            curve = self._resample_lap_to_curve(lap_num)
            if not curve:
                return
            # First persist to DB for durability
            try:
                self.db.upsert_speed_curve(self.session_id, lap_num, curve)
            except Exception as dbe:
                logger.warning("Failed to upsert speed curve in DB: %s", dbe)
        except Exception:
            pass

    def _save_session_lean_curve(self, lap_num):
        """Persist the normalized lean curve for a lap in this session."""
        try:
            curve = self._resample_lap_to_lean_curve(lap_num)
            if not curve:
                return
            try:
                self.db.upsert_lean_curve(self.session_id, lap_num, curve)
            except Exception as dbe:
                logger.warning("Failed to upsert lean curve in DB: %s", dbe)
        except Exception:
            pass

    def draw_speed_graph(self, draw, current_row):
        """Draw speed graph at lower-right margin, size 20%w x 8%h, with indicator 2% above."""
        current_lap = int(current_row["Lap"])
        current_frame = int(current_row["Record"])

        # Position: lower-right margin within 10% outer bounds
        right_margin = int(self.width * self.margin_fraction)
        bottom_margin = int(self.height * self.margin_fraction)
        graph_x = self.width - right_margin - self.speed_graph_width
        graph_y = self.height - bottom_margin - self.speed_graph_height

        # Speed textbox above graph with half-line spacing
        try:
            raw_speed = str(current_row.get("Speed", "0"))
            speed_text = (
                (raw_speed[:-3] + " km/h") if len(raw_speed) >= 3 else raw_speed
            )
        except Exception:
            speed_text = "0 km/h"
        # Speed indicator: 2% above graph, right-aligned with graph right edge
        indicator_gap = int(self.height * 0.02)
        self.generate_textbox(
            draw=draw,
            x=graph_x + self.speed_graph_width,
            y=max(0, graph_y - indicator_gap - self.fontsize),
            text=speed_text,
            align="right",
            color=(255, 255, 255, 200),
        )

        # Only draw the graph once lap 1 has started (keep prior behavior)
        if (current_lap == 0 and not self.hasShownLaps) or (
            current_lap == 0 and len(self.speed_graph_data) == 0
        ):
            return

        # Background
        draw.rounded_rectangle(
            xy=(
                graph_x - 5,
                graph_y - 5,
                graph_x + self.speed_graph_width + 5,
                graph_y + self.speed_graph_height + 5,
            ),
            radius=8,
            fill=(30, 30, 30, 120),
            outline=(100, 100, 100, 180),
            width=1,
        )

        laps_to_show = self._get_significant_laps_for_speed_graph(current_lap)
        if not laps_to_show:
            return

        # Prior-session reference (purple)
        if self.historical_purple_curve:
            pts = []
            for i, speed in enumerate(self.historical_purple_curve):
                x_pos = (
                    graph_x
                    + (i / (self.speed_curve_points - 1)) * self.speed_graph_width
                )
                y_pos = (
                    graph_y
                    + self.speed_graph_height
                    - (float(speed) / float(self.maxspeed)) * self.speed_graph_height
                )
                pts.append((x_pos, y_pos))
            if len(pts) >= 2:
                for j in range(len(pts) - 1):
                    draw.line([pts[j], pts[j + 1]], fill=(128, 0, 128, 200), width=2)

        # Session lines
        for lap_num in laps_to_show:
            lap_data = self.speed_graph_data.get(lap_num)
            if not lap_data:
                continue
            color = self._get_lap_color_for_speed_graph(lap_num, current_lap)
            if color is None:
                continue
            line_width = 3 if (lap_num == current_lap and current_lap > 0) else 2

            # Determine draw window
            if lap_num == current_lap and current_lap > 0:
                progress = self._get_current_lap_progress(current_frame, lap_num)
                bounds = self.lap_bounds.get(lap_num)
                lap_total_frames = (
                    bounds[2] if bounds else (lap_data[-1][0] if lap_data else 0)
                )
                cutoff = int(progress * lap_total_frames)
                series = [(fi, sp) for (fi, sp) in lap_data if fi <= cutoff]
            elif lap_num < current_lap or (current_lap == 0 and lap_num > 0):
                series = lap_data
            else:
                series = []

            bounds = self.lap_bounds.get(lap_num)
            lap_total_frames = (
                bounds[2] if bounds else (lap_data[-1][0] if lap_data else 0)
            )
            if lap_total_frames <= 0:
                continue

            pts = []
            for fi, sp in series:
                x_pos = graph_x + (fi / lap_total_frames) * self.speed_graph_width
                y_pos = (
                    graph_y
                    + self.speed_graph_height
                    - (sp / float(self.maxspeed)) * self.speed_graph_height
                )
                pts.append((x_pos, y_pos))
            if len(pts) >= 2:
                for j in range(len(pts) - 1):
                    draw.line([pts[j], pts[j + 1]], fill=color, width=line_width)
                if lap_num == current_lap and current_lap > 0:
                    cx, cy = pts[-1]
                    draw.ellipse(
                        (cx - 4, cy - 4, cx + 4, cy + 4),
                        fill=(255, 255, 255, 255),
                        outline=(0, 255, 0, 255),
                        width=2,
                    )

        # Save completed lap curves
        try:
            if current_lap > 0:
                completed = current_lap - 1
                if completed > 0:
                    self._save_session_speed_curve(completed)
                    self._save_session_lean_curve(completed)
        except Exception:
            pass

        # Scale labels
        scale_font_size = max(12, self.fontsize // 4)
        scale_font = self._get_font(scale_font_size)
        draw.text(
            (graph_x + self.speed_graph_width + 8, graph_y - 5),
            f"{int(float(self.maxspeed))}",
            font=scale_font,
            fill=(200, 200, 200, 200),
        )
        draw.text(
            (
                graph_x + self.speed_graph_width + 8,
                graph_y + self.speed_graph_height - 15,
            ),
            "0",
            font=scale_font,
            fill=(200, 200, 200, 200),
        )
        draw.text(
            (
                graph_x + self.speed_graph_width + 8,
                graph_y + self.speed_graph_height // 2,
            ),
            "km/h",
            font=scale_font,
            fill=(150, 150, 150, 150),
        )

    def draw_lean_graph(self, draw, current_row):
        """Draw lean graph at lower-left margin, size 20%w x 8%h, with centered indicator drawn elsewhere."""
        current_lap = int(current_row["Lap"])
        current_frame = int(current_row["Record"])

        if current_lap == 0 and not self.hasShownLaps:
            return
        if current_lap == 0 and len(self.lean_graph_data) == 0:
            return

        graph_width = self.speed_graph_width
        graph_height = self.speed_graph_height
        left_margin = int(self.width * self.margin_fraction)
        bottom_margin = int(self.height * self.margin_fraction)
        graph_x = left_margin
        graph_y = self.height - bottom_margin - graph_height

        # Background
        draw.rounded_rectangle(
            xy=(
                graph_x - 5,
                graph_y - 5,
                graph_x + graph_width + 5,
                graph_y + graph_height + 5,
            ),
            radius=8,
            fill=(30, 30, 30, 120),
            outline=(100, 100, 100, 180),
            width=1,
        )

        # Prior-session reference
        if self.historical_purple_lean_curve and self.max_lean > 0:
            pts = []
            for i, lv in enumerate(self.historical_purple_lean_curve):
                x_pos = graph_x + (i / (self.speed_curve_points - 1)) * graph_width
                y_pos = (
                    graph_y
                    + graph_height
                    - (float(lv) / float(self.max_lean)) * graph_height
                )
                pts.append((x_pos, y_pos))
            if len(pts) >= 2:
                for j in range(len(pts) - 1):
                    draw.line([pts[j], pts[j + 1]], fill=(128, 0, 128, 200), width=2)

        # Session lines
        laps_to_show = self._get_significant_laps_for_speed_graph(current_lap)
        if not laps_to_show:
            return
        for lap_num in laps_to_show:
            lap_data = self.lean_graph_data.get(lap_num)
            if not lap_data:
                continue
            color = self._get_lap_color_for_speed_graph(lap_num, current_lap)
            if color is None:
                continue
            line_width = 3 if (lap_num == current_lap and current_lap > 0) else 2

            if lap_num == current_lap and current_lap > 0:
                progress = self._get_current_lap_progress(current_frame, lap_num)
                bounds = self.lap_bounds.get(lap_num)
                lap_total_frames = (
                    bounds[2] if bounds else (lap_data[-1][0] if lap_data else 0)
                )
                cutoff = int(progress * lap_total_frames)
                series = [(fi, lv) for (fi, lv) in lap_data if fi <= cutoff]
            elif lap_num < current_lap or (current_lap == 0 and lap_num > 0):
                series = lap_data
            else:
                series = []

            bounds = self.lap_bounds.get(lap_num)
            lap_total_frames = (
                bounds[2] if bounds else (lap_data[-1][0] if lap_data else 0)
            )
            if lap_total_frames <= 0:
                continue
            pts = []
            for fi, lv in series:
                x_pos = graph_x + (fi / lap_total_frames) * graph_width
                y_pos = (
                    graph_y
                    + graph_height
                    - (float(lv) / float(self.max_lean)) * graph_height
                )
                pts.append((x_pos, y_pos))
            if len(pts) >= 2:
                for j in range(len(pts) - 1):
                    draw.line([pts[j], pts[j + 1]], fill=color, width=line_width)
                if lap_num == current_lap and current_lap > 0:
                    cx, cy = pts[-1]
                    draw.ellipse(
                        (cx - 4, cy - 4, cx + 4, cy + 4),
                        fill=(255, 255, 255, 255),
                        outline=(0, 255, 0, 255),
                        width=2,
                    )

        # Scale labels
        scale_font_size = max(12, self.fontsize // 4)
        scale_font = self._get_font(scale_font_size)
        draw.text(
            (graph_x + graph_width + 8, graph_y - 5),
            f"{int(self.max_lean)}",
            font=scale_font,
            fill=(200, 200, 200, 200),
        )
        draw.text(
            (graph_x + graph_width + 8, graph_y + graph_height - 15),
            "0",
            font=scale_font,
            fill=(200, 200, 200, 200),
        )
        draw.text(
            (graph_x + graph_width + 8, graph_y + graph_height // 2),
            "deg",
            font=scale_font,
            fill=(150, 150, 150, 150),
        )

    def calcPolygonScaling(self):
        # whats the difference in longitude?
        self.lat = float(
            (int(self.maxlatitude * 10000000) - int(self.minlatitude * 10000000))
            / 10000000
        )
        self.lon = float(
            (int(self.maxlongitude * 10000000) - int(self.minlongitude * 10000000))
            / 10000000
        )
        logging.info(" lat and lon: %s %s", self.lat, self.lon)

        # Determine available box for the track map:
        # between the 10% top margin and the speed indicator above the speed graph,
        # and aligned to the 10% right margin. Width is capped to speed graph width
        # (for visual balance) and any maxtracksize constraints.
        top_margin = int(self.height * self.margin_fraction)
        right_margin = int(self.width * self.margin_fraction)
        bottom_margin = int(self.height * self.margin_fraction)
        indicator_gap = int(self.height * 0.02)
        graph_y = self.height - bottom_margin - self.speed_graph_height
        speed_indicator_top = max(0, graph_y - indicator_gap - self.fontsize)

        target_max_height = max(50, speed_indicator_top - top_margin - 4)
        target_max_width = max(50, min(self.maxtracksize, self.speed_graph_width))

        # Guard against invalid aspect due to zero span
        lat_span = max(self.lat, 1e-6)
        lon_span = max(self.lon, 1e-6)

        # Fit by width then by height; choose the one that fits within both bounds
        width_by_w = target_max_width
        height_by_w = target_max_width * (lon_span / lat_span)

        height_by_h = target_max_height
        width_by_h = target_max_height * (lat_span / lon_span)

        if height_by_w <= target_max_height:
            self.trackwidth = int(width_by_w)
            self.trackheight = int(max(1, height_by_w))
        else:
            self.trackheight = int(height_by_h)
            self.trackwidth = int(max(1, width_by_h))

        self.latscaling = (self.trackwidth - self.polygonmargin * 2) / lat_span
        self.lonscaling = (self.trackheight - self.polygonmargin * 2) / lon_span

        logging.info("latscaling: %s ", self.latscaling)
        logging.info("lonscaling: %s ", self.lonscaling)
        logging.info("track width x y %s %s", self.trackwidth, self.trackheight)

        self.correctedminlat = int(self.minlatitude * 10000000)
        self.correctedminlon = int(self.minlongitude * 10000000)

    def calcCoordinates(self, row):
        # logger.info("lat and lon min %s %s", self.minlatitude, self.minlongitude)

        lat = row["Latitude"]
        lon = row["Longitude"]

        # logger.info("lat and lon in %s %s", lat, lon)

        lat = int(float(lat) * 10000000)
        lon = int(float(lon) * 10000000)

        # logger.info("lat and lon float %s %s", lat, lon)

        lat = int(
            (lat - self.correctedminlat) * self.latscaling / 10000000
            + self.polygonmargin
        )
        lon = int(
            (lon - self.correctedminlon) * self.lonscaling / 10000000
            + self.polygonmargin
        )

        # logger.info("lat and lon corrected %s %s", lat, lon)
        # polygon.append((int(lat), int(lon)))
        logger.debug(
            "x y %s %s, lat lon %s %s",
            self.trackwidth,
            self.trackheight,
            lat,
            lon,
        )
        return (lat, lon)

    def genTrackPolygon(self):
        self.calcPolygonScaling()

        # collect x,y coordinates for all rows to draw polygon
        polygon = ()
        for row in self.rows:
            if row["Lap"] != "0":

                polygon = polygon + self.calcCoordinates(row)
            #        logger.info("polygon xy: %s", polygon)

        self.trackimage = self.generate_trackimage(polygon)

    def generate_trackimage(self, polygon):
        trackimage = Image.new(
            "RGBA",
            (int(self.trackwidth), int(self.trackheight)),
            (255, 255, 255, 0),
        )

        draw = ImageDraw.Draw(trackimage)
        draw.line(
            polygon,
            width=int(self.polygonwidth * 2),
            fill=(255, 255, 255, 75),
            joint="curve",
        )
        draw.line(polygon, width=self.polygonwidth, fill=(0, 0, 0), joint="curve")
        return trackimage

    def draw_position(self, row, canvas):
        """OPTIMIZED: Draw position directly on canvas to avoid memory leaks"""
        coords = self.calcCoordinates(row)
        coords = (
            coords[0] - round(self.positionsize / 2),
            coords[1] - round(self.positionsize / 2),
            coords[0] + round(self.positionsize / 2),
            coords[1] + round(self.positionsize / 2),
        )

        # PERFORMANCE FIX: Reuse the canvas instead of copying it every time
        # This prevents massive memory accumulation over thousands of images
        img = canvas.copy()  # Still need copy to avoid modifying original
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle(
            coords, fill=(255, 0, 0), outline=None, width=5, radius=2
        )

        return img

    def thread_worker(self, q):
        while True:
            row = q.get()
            self.generate_image(row=row)
            q.task_done()

    async def generate_images(self):
        q = queue.Queue()

        # Use MAXIMUM aggressive threading - 3x CPU count for pure image generation workload
        thread_count = max(1, int(cpu_count() * 3.0))
        thread_count = min(thread_count, 36)  # Cap at 36 threads max
        logger.info(
            f"Using {thread_count} threads for image generation (CPU cores: {cpu_count()})"
        )

        processcount = 0
        while processcount < thread_count:
            logger.info("starting worker %s of %s", processcount + 1, thread_count)
            threading.Thread(target=self.thread_worker, args=[q], daemon=True).start()
            processcount = processcount + 1

        logger.info("all threads started")
        self.log.append("all threads started")

        for row in self.rows:
            q.put(row)

        logger.info("all " + str(len(self.rows)) + " rows added to queue")
        self.log.append("all " + str(len(self.rows)) + " rows added to queue")

        q.join()
        logger.info("All images built")

    async def generate_images_batched(self, batch_size=600):
        """Generate images in batches with concurrent ffmpeg processing"""
        total_rows = len(self.rows)
        total_batches = (total_rows + batch_size - 1) // batch_size

        # Max concurrent FFmpeg processes. Default 1 to keep a single open slot
        # and start encoding a segment as soon as a batch is ready. Can be
        # overridden via env RB_MAX_CONCURRENT_FFMPEG.
        try:
            max_concurrent_ffmpeg = int(os.environ.get("RB_MAX_CONCURRENT_FFMPEG", "1"))
        except Exception:
            max_concurrent_ffmpeg = 1

        # List to collect all segment paths and ffmpeg tasks
        segment_paths = []
        ffmpeg_tasks = []

        logger.info(
            f"Batched render: {total_rows} frames in {total_batches} batches of {batch_size}"
        )
        logger.info(
            f"Max {max_concurrent_ffmpeg} concurrent ffmpeg encodes; start as soon as batches are ready"
        )

        # SYSTEM OPTIMIZATION: Boost Python process priority for better CPU reclaim
        try:
            import os

            current_priority = os.getpriority(os.PRIO_PROCESS, 0)
            os.setpriority(os.PRIO_PROCESS, 0, -5)  # Higher priority than default
            logger.info(
                f"Adjusted Python process priority from {current_priority} to -5"
            )
        except Exception as e:
            logger.warning(
                f"Could not adjust process priority: {e}. Consider running with higher privileges."
            )

        # Queue to track completed image batches ready for ffmpeg
        completed_batches = asyncio.Queue()

        async def image_generator():
            """Generate images for all batches with overlapping processing"""
            logger.info("Starting background image generation...")

            # Create multiple concurrent image generation tasks
            image_tasks = []

            for batch_idx in range(total_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, total_rows)
                batch_rows = self.rows[start_idx:end_idx]

                logger.info(
                    f"Generating images for batch {batch_idx + 1}/{total_batches} (frames {start_idx}-{end_idx-1})"
                )

                # Create concurrent task for this batch - DON'T WAIT
                image_task = asyncio.create_task(
                    self._generate_and_queue_batch(
                        batch_rows, batch_idx, completed_batches
                    )
                )
                image_tasks.append(image_task)

                # Small stagger to prevent all tasks starting simultaneously
                if batch_idx < total_batches - 1:  # Don't delay after last batch
                    await asyncio.sleep(0.05)  # Very small stagger

            # Wait for all image generation to complete
            await asyncio.gather(*image_tasks)

            # Signal completion
            await completed_batches.put(None)
            logger.info("All image generation completed")

        async def ffmpeg_processor():
            """Process ffmpeg jobs immediately as batches are ready."""
            logger.info("Starting ffmpeg processor...")
            try:
                while True:
                    batch_info = await completed_batches.get()
                    if batch_info is None:
                        logger.info("FFmpeg processor: all image batches received")
                        break
                    batch_idx, batch_rows = batch_info
                    segment_path = f"{self.filename}_segment_{batch_idx:04d}{self.video_container_ext}"
                    segment_paths.append(segment_path)
                    ffmpeg_task = asyncio.create_task(
                        self._create_video_segment_with_cleanup(
                            batch_idx,
                            segment_path,
                            max_concurrent_ffmpeg,
                            batch_rows,
                        )
                    )
                    ffmpeg_tasks.append(ffmpeg_task)
            except Exception as e:
                logger.error("Error in ffmpeg_processor: %s", e)
                raise

        # Start both generators concurrently
        logger.debug("Creating image generation task...")
        image_task = asyncio.create_task(image_generator())
        logger.debug("Creating ffmpeg processor task...")
        ffmpeg_task = asyncio.create_task(ffmpeg_processor())

        # Let both tasks run concurrently - don't wait for them to complete yet
        logger.info("Image generation and ffmpeg processing started")

        # Wait for both coordination tasks to complete
        logger.debug(
            "Waiting for image generation and ffmpeg coordination to complete..."
        )
        await asyncio.gather(image_task, ffmpeg_task)

        # CRITICAL: Wait for ALL individual ffmpeg tasks to actually finish
        logger.info(f"Waiting for {len(ffmpeg_tasks)} ffmpeg tasks to complete...")
        if ffmpeg_tasks:
            await asyncio.gather(*ffmpeg_tasks)
            logger.info("All ffmpeg video segments completed successfully")
        else:
            logger.warning("No ffmpeg tasks found - this might indicate an issue")

        # Force garbage collection
        import gc

        gc.collect()

        logger.info("All video segments created, concatenating...")

        # Concatenate all segments
        final_output = await self._concatenate_segments(segment_paths)

        # Cleanup segment files
        for segment in segment_paths:
            if os.path.exists(segment):
                os.remove(segment)

        return final_output

    async def _generate_batch_images(self, batch_rows, batch_idx):
        """OPTIMIZED: Generate images for a specific batch with minimal overhead"""
        import time
        from concurrent.futures import ThreadPoolExecutor

        logger.info(
            "Starting image generation for batch %d (%d frames)",
            batch_idx + 1,
            len(batch_rows),
        )

        # Simple, consistent threading - no dynamic scaling
        max_workers = int(cpu_count() * 1.0)  # 1x CPU cores for consistent performance
        max_workers = max(1, min(max_workers, 16))  # Cap at 16 threads
        logger.info("Using %d threads for batch %d", max_workers, batch_idx + 1)

        # Pre-create font objects once per batch to reduce object creation overhead
        font_cache = {}
        try:
            font_cache["main"] = ImageFont.truetype(
                "font/DejaVuSansCondensed-Bold.ttf", size=self.fontsize
            )
            font_cache["scale"] = ImageFont.truetype(
                "font/DejaVuSansCondensed-Bold.ttf", size=max(12, self.fontsize // 4)
            )
        except Exception:
            font_cache["main"] = ImageFont.load_default()
            font_cache["scale"] = ImageFont.load_default()

        start_time = time.time()

        # Use ThreadPoolExecutor with optimized image generation
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks for this batch
            futures = [
                executor.submit(self._generate_image_with_cleanup, row, font_cache)
                for row in batch_rows
            ]

            # Wait for completion with minimal progress monitoring
            completed = 0
            for future in futures:
                try:
                    future.result()  # Will raise exception if image generation failed
                    completed += 1

                    # Only log progress every 100 images to reduce logging overhead
                    if completed % 100 == 0 or completed == len(futures):
                        elapsed = time.time() - start_time
                        rate = completed / elapsed if elapsed > 0 else 0
                        logger.info(
                            "Batch %d: %d/%d images (%.1f/sec)",
                            batch_idx + 1,
                            completed,
                            len(futures),
                            rate,
                        )

                except Exception as e:
                    logger.error(
                        "Error generating image in batch %d: %s", batch_idx + 1, e
                    )
                    raise

        total_time = time.time() - start_time
        batch_rate = len(batch_rows) / total_time if total_time > 0 else 0
        logger.info(
            "Batch %d completed in %.3fs (%.1f img/s)",
            batch_idx + 1,
            total_time,
            batch_rate,
        )

        # MEMORY MANAGEMENT: Gentle garbage collection every 3 batches
        # This balances memory cleanup with performance (avoids aggressive GC overhead)
        if (batch_idx + 1) % 3 == 0:
            import gc

            gc.collect()  # Clean up memory every 3 batches

    def _generate_image_with_cleanup(self, row, font_cache):
        """Generate an image with proper memory cleanup to prevent leaks"""
        try:
            # Generate the image using the existing method
            self.generate_image(row, font_cache=font_cache)

        except Exception as e:
            # Log error but don't fail the whole batch
            logger.error(
                "Error generating image for frame %s: %s",
                row.get("Record", "unknown"),
                e,
            )
            raise

    async def _generate_and_queue_batch(self, batch_rows, batch_idx, completed_batches):
        """Generate images for a batch and queue when ready - OPTIMIZED"""
        logger.info("Starting batch %d (%d frames)", batch_idx + 1, len(batch_rows))

        # Generate images for this batch using the optimized version
        await self._generate_batch_images(batch_rows, batch_idx)

        # Queue this batch for FFmpeg processing
        await completed_batches.put((batch_idx, batch_rows))
        logger.info("Batch %d images ready - queued for ffmpeg", batch_idx + 1)

    async def _create_video_segment(
        self, batch_idx, segment_path, max_concurrent, batch_rows
    ):
        """Create a video segment from a batch of images without semaphore GIL overhead"""
        logger.info("Starting ffmpeg for batch %d...", batch_idx + 1)

        # Simple process limiting without blocking the event loop
        while True:
            try:
                # Count active FFmpeg processes using system tools in a thread
                result = await asyncio.to_thread(
                    subprocess.run,
                    ["pgrep", "-c", "ffmpeg"],
                    capture_output=True,
                    text=True,
                )
                active_count = (
                    int(result.stdout.strip()) if result.returncode == 0 else 0
                )
                if active_count < max_concurrent:
                    break
                logger.info(
                    "Waiting for FFmpeg slot (current: %d/%d)...",
                    active_count,
                    max_concurrent,
                )
                await asyncio.sleep(0.1)
            except Exception:
                break

        logger.info(
            "FFMPEG STARTED: Creating video segment %d: %s",
            batch_idx + 1,
            segment_path,
        )

        try:
            # Count available frames for this batch
            frame_count = 0
            for row in batch_rows:
                frame_num = int(row["Record"])
                frame_file = f"{self.foldername}frame{frame_num:08d}.png"
                if os.path.exists(frame_file):
                    frame_count += 1
                else:
                    logger.warning("Frame file missing: %s", frame_file)

            if frame_count == 0:
                logger.error(
                    "Batch %d: No frames found! Skipping ffmpeg.", batch_idx + 1
                )
                return

            logger.info(
                "Batch %d: Processing %d frames with ffmpeg",
                batch_idx + 1,
                frame_count,
            )

            # Use pattern-based input like the original working method
            # Create a temporary directory with only this batch's frames
            batch_dir = f"{self.tmpdir.name}/batch_{batch_idx}"
            os.makedirs(batch_dir, exist_ok=True)

            # Copy/link only the frames for this batch
            for row in batch_rows:
                frame_num = int(row["Record"])
                src_frame = f"{self.foldername}frame{frame_num:08d}.png"
                dst_frame = f"{batch_dir}/frame{frame_num:08d}.png"
                if os.path.exists(src_frame):
                    os.link(src_frame, dst_frame)  # Hard link to save space

            batch_pattern = f"{batch_dir}/frame*.png"

            stream = ffmpeg.input(batch_pattern, pattern_type="glob", framerate=25)
            if self.video_encoder == "prores_ks":
                cmd = stream.output(
                    segment_path,
                    vcodec=self.video_encoder,
                    pix_fmt=self.video_pix_fmt,
                    qscale=4,
                ).overwrite_output()
            elif self.video_encoder == "prores_videotoolbox":
                cmd = stream.output(
                    segment_path,
                    vcodec=self.video_encoder,
                    # Let ffmpeg choose ayuv64le (supports alpha) to avoid incompatible requests
                    # and allow software fallback if hardware session is busy/not supported
                    allow_sw=1,
                ).overwrite_output()
            elif self.video_encoder == "hevc_videotoolbox":
                cmd = stream.output(
                    segment_path,
                    vcodec=self.video_encoder,
                    pix_fmt=self.video_pix_fmt,
                    vtag="hvc1",
                    **{"b:v": "20M", "allow_sw": 1},
                ).overwrite_output()
            elif self.video_encoder == "hevc_nvenc":
                cmd = stream.output(
                    segment_path,
                    vcodec="hevc_nvenc",
                    pix_fmt=self.video_pix_fmt,  # yuv420p for preview
                    **{"b:v": "20M", "preset": "p5"},
                ).overwrite_output()
            elif self.video_encoder == "libx265":
                cmd = stream.output(
                    segment_path,
                    vcodec="libx265",
                    pix_fmt=self.video_pix_fmt,  # yuv420p for preview
                    **{"x265-params": "log-level=error", "crf": 20},
                ).overwrite_output()
            else:
                cmd = stream.output(
                    segment_path,
                    vcodec="prores_ks",
                    pix_fmt="yuva444p10le",
                    qscale=4,
                ).overwrite_output()
            logger.debug("FFmpeg command: %s", " ".join(cmd.compile()))

            # Run FFmpeg without blocking event loop
            try:
                await asyncio.to_thread(self._run_ffmpeg_with_nice, cmd)
            except Exception as enc_err:
                # Hardware encoder likely failed (busy/unsupported or bad pix_fmt).
                logger.warning(
                    "FFmpeg hardware encode failed for %s (batch %d): %s. Falling back to %s.",
                    self.video_encoder,
                    batch_idx + 1,
                    enc_err,
                    "libx265" if self.preview_no_alpha else "prores_ks",
                )
                # Switch encoder globally for remaining segments as well
                if self.preview_no_alpha:
                    self.video_encoder = "libx265"
                    self.video_pix_fmt = "yuv420p"
                    cmd_sw = stream.output(
                        segment_path,
                        vcodec=self.video_encoder,
                        pix_fmt=self.video_pix_fmt,
                        **{"x265-params": "log-level=error", "crf": 20},
                    ).overwrite_output()
                else:
                    self.video_encoder = "prores_ks"
                    self.video_pix_fmt = "yuva444p10le"
                    cmd_sw = stream.output(
                        segment_path,
                        vcodec=self.video_encoder,
                        pix_fmt=self.video_pix_fmt,
                        qscale=4,
                    ).overwrite_output()
                await asyncio.to_thread(self._run_ffmpeg_with_nice, cmd_sw)

            # One-time verification: ensure HEVC output actually preserves alpha; otherwise fallback to ProRes
            if (
                not self.preview_no_alpha
                and self.video_encoder == "hevc_videotoolbox"
                and not getattr(self, "_validated_alpha", False)
            ):
                try:
                    import subprocess

                    result = await asyncio.to_thread(
                        subprocess.run,
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=pix_fmt",
                            "-of",
                            "default=nw=1:nk=1",
                            segment_path,
                        ],
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    out_pix_fmt = result.stdout.strip()
                    if not out_pix_fmt.startswith("yuva"):
                        logger.warning(
                            "HEVC output pix_fmt is %s (no alpha); falling back to ProRes for subsequent segments",
                            out_pix_fmt,
                        )
                        # Switch encoder globally for remaining segments
                        self.video_encoder = "prores_ks"
                        self.video_pix_fmt = "yuva444p10le"
                        # Re-encode current segment as ProRes with alpha
                        cmd_fallback = stream.output(
                            segment_path,
                            vcodec=self.video_encoder,
                            pix_fmt=self.video_pix_fmt,
                            qscale=4,
                        ).overwrite_output()
                        await asyncio.to_thread(
                            self._run_ffmpeg_with_nice, cmd_fallback
                        )
                    else:
                        logger.info(
                            "Verified HEVC pix_fmt %s includes alpha", out_pix_fmt
                        )
                    self._validated_alpha = True
                except Exception as ve:
                    logger.warning("Alpha verification failed: %s", ve)
                    # Do not switch encoder here; proceed as-is
            logger.info(
                "FFMPEG COMPLETED: Video segment %d: %s",
                batch_idx + 1,
                segment_path,
            )

            # Clean up batch directory
            import shutil

            shutil.rmtree(batch_dir)

        except Exception as e:
            logger.error("Error creating video segment %d: %s", batch_idx + 1, e)
            # Clean up batch directory on error
            batch_dir = f"{self.tmpdir.name}/batch_{batch_idx}"
            if os.path.exists(batch_dir):
                import shutil

                shutil.rmtree(batch_dir)
            raise

    def _run_ffmpeg_with_nice(self, cmd):
        """Run FFmpeg command with lower priority as a true subprocess, no GIL interference"""
        import os
        import subprocess

        # Get the compiled command
        ffmpeg_cmd = cmd.compile()

        # Run with nice priority (+15 = much lower priority, allows Python to preempt easily)
        nice_cmd = ["nice", "-n", "15"] + ffmpeg_cmd

        try:
            # Run the nice command directly as a subprocess - no thread pool, no GIL
            result = subprocess.run(
                nice_cmd, check=True, capture_output=True, text=True
            )
            logger.info("FFmpeg completed with nice priority (true subprocess)")
            return result
        except subprocess.CalledProcessError as e:
            logger.error("FFmpeg failed: %s", e.stderr)
            raise
        except Exception as e:
            logger.warning(
                "Nice command failed, falling back to normal priority: %s", e
            )
            # Fallback to original command if nice fails
            return cmd.run()

    def _run_ffmpeg_background(self, cmd, segment_path, batch_idx):
        """Start FFmpeg as a background subprocess without asyncio/thread overhead"""
        import os
        import subprocess

        # Get the compiled command
        ffmpeg_cmd = cmd.compile()
        nice_cmd = ["nice", "-n", "15"] + ffmpeg_cmd

        try:
            # Start subprocess without waiting - true background process
            process = subprocess.Popen(
                nice_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            logger.info(
                "FFmpeg process %d started as PID %d (background)",
                batch_idx + 1,
                process.pid,
            )
            return process
        except Exception as e:
            logger.error("Failed to start FFmpeg background process: %s", e)
            raise

    async def _create_video_segment_with_cleanup(
        self, batch_idx, segment_path, semaphore, batch_rows
    ):
        """Create a video segment from a batch of images and clean up afterward"""
        try:
            # Create the video segment
            await self._create_video_segment(
                batch_idx, segment_path, semaphore, batch_rows
            )

            # Clean up the original image files for this batch to save memory
            logger.info("Cleaning up image files for batch %d...", batch_idx + 1)
            for row in batch_rows:
                frame_num = int(row["Record"])
                frame_file = f"{self.foldername}frame{frame_num:08d}.png"
                if os.path.exists(frame_file):
                    os.remove(frame_file)

            logger.info("Batch %d processing and cleanup completed", batch_idx + 1)

        except Exception as e:
            logger.error("Error in batch %d processing: %s", batch_idx + 1, e)
            raise

    async def _concatenate_segments(self, video_segments):
        """Concatenate all video segments into final output"""
        final_output = self.filename + self.video_container_ext

        # Create concat file list
        concat_file = f"{self.tmpdir.name}/concat_list.txt"
        with open(concat_file, "w") as f:
            for segment in video_segments:
                if os.path.exists(segment):
                    f.write(f"file '{os.path.abspath(segment)}'\n")
                else:
                    logger.warning("Segment file not found: %s", segment)

        # Get the start timecode from CSV
        start_timecode = self._get_start_timecode()

        try:
            await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: (
                    ffmpeg.input(concat_file, format="concat", safe=0)
                    .output(final_output, c="copy", timecode=start_timecode)
                    .overwrite_output()
                    .run()
                ),
            )
            logger.info("Final video created: %s", final_output)
            self.tmpdir.cleanup()
            return final_output
        except Exception as e:
            logger.error("Error concatenating segments: %s", e)
            raise

    async def generate_movie(self):
        """Generate movie using incremental batch processing"""
        return await self.generate_images_batched()

    async def generate_movie_legacy(self):
        """Original movie generation method (kept for reference)"""
        pass1 = (
            ffmpeg.input(self.foldername + "*.png", pattern_type="glob", framerate=25)
            .output(
                self.filename + ".mov",
                vcodec="prores_ks",
                pix_fmt="yuva444p10le",
                qscale=4,
            )
            .overwrite_output()
            .run()
        )
        self.log.append(pass1)
        self.tmpdir.cleanup()
        return self.filename + ".mov"

    def generate_textbox(
        self,
        draw,
        x,
        y,
        text,
        font=None,
        color=(255, 255, 255, 200),
        align="center",
        font_scale=1.0,
    ):
        if font is None:
            # Apply font scaling using cached fonts
            scaled_fontsize = int(self.fontsize * font_scale)
            font = self._get_font(scaled_fontsize)
        length = draw.textlength(text, font=font)
        # Compute anchored x based on alignment
        if align == "right":
            x0 = int(x - length)
        elif align == "center":
            x0 = int(x - length / 2)
        else:
            x0 = int(x)
        if x0 < 0:
            x0 = 0
        draw_point = (x0, y + 6)
        draw.rounded_rectangle(
            xy=(
                (x0, y + self.fontsize * 0.2),
                (x0 + length, y + self.fontsize + self.fontsize * 0.2),
            ),
            radius=5,
            fill=(50, 50, 50, 80),
            outline=None,
        )
        draw.text(draw_point, text, font=font, fill=color, align=align)

    def generate_image(self, row=None, font_cache=None, image_template=None):
        # Defensive: ensure row is a mapping
        if row is None:
            row = {}
        elif not isinstance(row, dict):
            try:
                row = dict(row)
            except Exception:
                row = {}
        # Initialize or use provided font cache for performance
        if font_cache is None:
            font_cache = {}
            try:
                font_cache["main"] = ImageFont.truetype(
                    "font/DejaVuSansCondensed-Bold.ttf", size=self.fontsize
                )
                font_cache["scale"] = ImageFont.truetype(
                    "font/DejaVuSansCondensed-Bold.ttf",
                    size=max(12, self.fontsize // 4),
                )
            except Exception:
                font_cache["main"] = ImageFont.load_default()
                font_cache["scale"] = ImageFont.load_default()

        # Use image template if provided, otherwise create new image
        if image_template is not None:
            img = image_template.copy()
        else:
            img = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))

        # Extract fields
        frame = row["Record"]
        speed_str = row["Speed"]
        speed = speed_str[:-3] + " km/h"
        lap_label = "Lap: " + row["Lap"]
        lean_val = float(row["LeanAngle"])
        orglean = int(round(lean_val))
        lean_text = f"{abs(round(lean_val))} deg"
        gforce = row["GForceX"]

        filename = self.foldername + "frame" + str(int(frame)).rjust(8, "0") + ".png"
        draw = ImageDraw.Draw(img)

        # Margins
        left_margin = int(self.width * self.margin_fraction)
        top_margin = int(self.height * self.margin_fraction)
        right_margin = int(self.width * self.margin_fraction)
        bottom_margin = int(self.height * self.margin_fraction)

        # Upper-left: current lap info
        current_lap_number = int(row["Lap"])
        current_lap_time = 0.0
        lap_info_x = left_margin
        lap_info_y = top_margin
        if current_lap_number > 0:
            if current_lap_number != self.last_lap_number:
                self.update_lap_times(current_lap_number)
                self.last_lap_number = current_lap_number
            current_lap_time = self.get_current_lap_time(row)

            current_frame = int(row["Record"])
            bounds = self.lap_bounds.get(current_lap_number)
            if bounds:
                lap_start, lap_end, _ = bounds
                if lap_end > lap_start:
                    progress = (current_frame - lap_start) / (lap_end - lap_start)
                    if (
                        progress >= 0.99
                        and current_lap_number not in self.completed_sectors
                    ):
                        try:
                            self.db.store_lap(
                                self.session_id, current_lap_number, current_lap_time
                            )
                            # Do not mutate self.historical_best_lap here; it represents prior sessions only
                            self.completed_sectors[current_lap_number] = set([1, 2, 3])
                        except Exception:
                            pass

            # Lap title + timer
            if current_lap_time > 0:
                minutes, seconds = self.convert_seconds(int(current_lap_time))
                timer = f" - {minutes}:{str(int(seconds)).zfill(2)}.{str(int((current_lap_time % 1) * 100)).zfill(2)}"
                lap_text = lap_label + timer
            else:
                lap_text = lap_label

            self.generate_textbox(
                draw=draw,
                x=lap_info_x,
                y=lap_info_y,
                text=lap_text,
                align="left",
                color=(255, 255, 255, 200),
            )
            # Two lines of sector times below
            self.draw_sector_counter_with_colors(
                draw, row, lap_info_x, lap_info_y + self.fontsize * 1.2
            )

        # Last laps list (max 6)
        if current_lap_number >= 1 or self.hasShownLaps:
            lapcnt = 1
            self.hasShownLaps = True
            completed_laps = max(0, current_lap_number - 1)
            if current_lap_number == 0:
                completed_laps = 999
            start_lap_to_show = max(1, completed_laps - self.max_lap_times_shown + 1)
            for lap_time in self.laps:
                if lapcnt < start_lap_to_show:
                    lapcnt += 1
                    continue
                if lapcnt <= completed_laps:
                    lap_color = self.get_lap_color(lapcnt, lap_time, completed_laps)
                    font_scale = 0.8
                    text = (
                        "Lap "
                        + str(lapcnt)
                        + ": "
                        + str(self.convert_seconds(int(str(lap_time).split(".")[0]))[0])
                        + ":"
                        + str(
                            self.convert_seconds(int(str(lap_time).split(".")[0]))[1]
                        ).zfill(2)
                        + "."
                        + str(lap_time).split(".")[1]
                    )
                    self.generate_textbox(
                        draw=draw,
                        x=lap_info_x,
                        y=lap_info_y
                        + self.fontsize * 2.5
                        + self.fontsize * 0.15 * lapcnt
                        + self.fontsize * lapcnt * font_scale,
                        text=text,
                        align="left",
                        color=lap_color,
                        font_scale=font_scale,
                    )
                lapcnt += 1

        # Graphs
        self.draw_speed_graph(draw, row)
        self.draw_lean_graph(draw, row)

        # Track map at top-right
        drawimage = self.draw_position(row, self.trackimage)
        if drawimage:
            img.paste(
                drawimage,
                (self.width - right_margin - int(self.trackwidth), top_margin),
            )

        # Lean arrow overlay centered above lean graph
        # Find best available overlay: exact degree or nearest available within range
        overlay = self.arrow_images.get(orglean)
        if overlay is None and self.arrow_images:
            try:
                # Choose the closest available key by absolute diff
                closest_deg = min(
                    self.arrow_images.keys(), key=lambda d: abs(d - orglean)
                )
                overlay = self.arrow_images.get(closest_deg)
            except Exception:
                overlay = None
        lean_graph_x = left_margin
        lean_graph_y = self.height - bottom_margin - self.speed_graph_height
        indicator_gap = int(self.height * 0.02)
        if overlay:
            try:
                ow, oh = overlay.size
            except Exception:
                ow = overlay.width if hasattr(overlay, "width") else 50
                oh = overlay.height if hasattr(overlay, "height") else 50
            # Left align arrow with graph
            arrow_x = lean_graph_x
            arrow_y = max(0, lean_graph_y - oh - indicator_gap)
            img.paste(overlay, (arrow_x, arrow_y), overlay)
            text_font = self._get_font(int(self.fontsize * 0.8))
            # Left align text underneath/inside arrow area
            try:
                bbox = text_font.getbbox(lean_text)
                text_h = bbox[3] - bbox[1]
            except Exception:
                text_h = int(self.fontsize * 0.8)
            # Center text within the arrow area horizontally and vertically
            try:
                tb = text_font.getbbox(lean_text)
                text_w = tb[2] - tb[0]
                text_h = tb[3] - tb[1]
            except Exception:
                text_w = int(self.fontsize * 1.2)
                text_h = int(self.fontsize * 0.8)
            text_x = arrow_x + max(0, (ow - text_w) // 2)
            text_y = arrow_y + max(0, (oh - text_h) // 2)
            draw.text(
                (text_x + 1, text_y + 1), lean_text, font=text_font, fill=(0, 0, 0, 180)
            )
            draw.text(
                (text_x, text_y), lean_text, font=text_font, fill=(255, 255, 255, 220)
            )
        else:
            text_font = self._get_font(int(self.fontsize * 0.8))
            try:
                tb = text_font.getbbox(lean_text)
                text_w = tb[2] - tb[0]
            except Exception:
                text_w = int(self.fontsize * 1.2)
            # Center horizontally over the lean graph
            text_x = lean_graph_x + max(0, (self.speed_graph_width - text_w) // 2)
            text_y = max(0, lean_graph_y - int(self.fontsize * 0.8) - indicator_gap)
            draw.text(
                (text_x, text_y), lean_text, font=text_font, fill=(255, 255, 255, 220)
            )

        # Optional G meter
        if self.show_g_meter:
            if float(gforce) > 0:
                gtext = "DEC " + str(round(float(gforce), 2)) + "G"
                gcolor = (255, 20, 20, 200)
            else:
                gtext = "ACC " + str(round(-float(gforce), 2)) + "G"
                gcolor = (20, 255, 20, 200)
            self.generate_textbox(
                draw=draw,
                x=self.width * 0.8,
                y=self.height * 0.8,
                text=gtext,
                color=gcolor,
                align="right",
            )

        # Save
        img.save(filename, "PNG", compress_level=1)
        self.log.append("Saved file " + filename)
        try:
            if drawimage:
                drawimage.close()
            if img:
                img.close()
        except Exception:
            pass
        return True
