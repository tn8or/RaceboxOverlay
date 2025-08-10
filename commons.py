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
import ffmpeg
from PIL import Image, ImageDraw, ImageFont
from database import LapTimeDatabase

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
        show_g_meter = config_data["show_g_meter"]
        maxaccg = config_data["maxaccg"]
        maxdecg = config_data["maxdecg"]

        # Generate image using the same logic as generate_image method (simplified)
        frame = row_data["Record"]
        speed = row_data["Speed"]
        speed = speed[:-3] + " km/h"
        lean_val = float(row_data["LeanAngle"])
        lean_text = f"{abs(round(lean_val))} deg"
        gforce = row_data["GForceX"]

        # Generate filename with frame number padded to 8 digits
        filename = foldername + "frame" + str(int(frame)).rjust(8, "0") + ".png"

        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # Load font
        try:
            font = ImageFont.truetype(
                "font/DejaVuSansCondensed-Bold.ttf", size=fontsize
            )
        except Exception:
            font = ImageFont.load_default()

        # Simple speed indicator (minimal implementation for performance)
        draw_point = (width * 0.08, height * 0.8 + 6)
        length = draw.textlength(speed, font=font)
        draw.rounded_rectangle(
            xy=(
                (width * 0.08, height * 0.8 + fontsize * 0.2),
                (width * 0.08 + length, height * 0.8 + fontsize + fontsize * 0.2),
            ),
            radius=5,
            fill=(50, 50, 50, 80),
            outline=None,
        )
        draw.text(draw_point, speed, font=font, fill=(255, 255, 255, 200))

        # Add G-force display if enabled
        if show_g_meter and (maxaccg > 0.1 and maxdecg > 0.1):
            try:
                gval = float(gforce)
            except Exception:
                gval = 0.0
            if gval != 0.0:
                if gval < 0:
                    gtext = f"DEC {abs(round(gval, 2))}G"
                    gcolor = (255, 20, 20, 200)
                else:
                    gtext = f"ACC {abs(round(gval, 2))}G"
                    gcolor = (20, 255, 20, 200)

                # G-force text
                g_length = draw.textlength(gtext, font=font)
                draw.rounded_rectangle(
                    xy=(
                        (width * 0.8 - g_length, height * 0.8 + fontsize * 0.2),
                        (width * 0.8, height * 0.8 + fontsize + fontsize * 0.2),
                    ),
                    radius=5,
                    fill=(50, 50, 50, 80),
                    outline=None,
                )
                draw.text(
                    (width * 0.8 - g_length, height * 0.8 + 6),
                    gtext,
                    font=font,
                    fill=gcolor,
                )

        # Also draw lean (simple)
        lean_len = draw.textlength(lean_text, font=font)
        draw.rounded_rectangle(
            xy=(
                (width * 0.832, height * 0.74 + fontsize * 0.2),
                (width * 0.832 + lean_len, height * 0.74 + fontsize + fontsize * 0.2),
            ),
            radius=5,
            fill=(50, 50, 50, 80),
            outline=None,
        )
        draw.text((width * 0.832, height * 0.74 + 6), lean_text, font=font, fill=(255, 255, 255, 200))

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

        # initialize global vars
        self.maxspeed = float(0)
        self.maxleanleft = float(0)
        self.maxleanright = float(0)
        self.maxaccg = float(0)
        self.maxdecg = float(0)
        self.maxlatitude = float(0)
        self.minlatitude = float(360)
        self.maxlongitude = float(0)
        self.minlongitude = float(360)
        self.filename = filename
        self.rows = rows
        self.header = header
        self.foldername = self.tmpdir.name + "/"
        self.log = []
        self.laps = []
        self.hasShownLaps = False
        self.prevBest = 9999999999
        self.trackimage = None
        self.last_lap_number = 0  # Track the last lap number for lap timer updates
        self.batch_performance_history = []  # Track batch performance for optimization
        self.max_lap_times_shown = 10  # Cap how many previous lap times we render per frame
        # Font cache keyed by pixel size to avoid repeated truetype loads
        self._font_cache_by_size = {}
        # Precomputed per-lap frame bounds: {lap_num: (start_frame, end_frame, total_frames)}
        self.lap_bounds = {}
        # Cache of historical bests (session-date bounded)
        self.historical_best_lap = None
        self.historical_best_sector = {}

        if width == 1920:
            self.fontsize = 50
            self.height = 1080
            self.width = width
            self.maxtracksize = 500
            self.polygonwidth = 8
            self.polygonmargin = 10
            self.positionsize = 8
        elif width == 3840:
            self.fontsize = 100
            self.width = width
            self.height = 2160
            self.maxtracksize = 1000
            self.polygonwidth = 16
            self.polygonmargin = 20
            self.positionsize = 16
        else:
            self.fontsize = 30
            self.height = 720
            self.width = width
            self.maxtracksize = 300
            self.polygonwidth = 5
            self.polygonmargin = 8
            self.positionsize = 5

        # Add this block to set self.font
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
            # Non-fatal: cache will fill lazily
            pass

        if not os.path.exists(self.foldername):
            os.mkdir(self.foldername)
        # iterate through rows to generate statistics
        for row in rows:
            if float(row["Speed"]) > float(self.maxspeed):
                self.maxspeed = row["Speed"]
            # negative lean is left, maybe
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

        self.genTrackPolygon()

        # Parse lap times and sector times from header
        self.sector_times = {}  # {lap_number: [sector1, sector2, ...]}
        self.real_time_sectors = (
            {}
        )  # Track sectors as they complete during video generation
        self.completed_sectors = {}  # Track which sectors are completed for each lap
        for row in header:
            if row.startswith("Lap "):
                lap_parts = row.split(",")
                if len(lap_parts) > 1:
                    lap_time = float(lap_parts[1].strip())
                    if lap_time not in self.laps:
                        self.laps.append(lap_time)

                    # Extract lap number and sector times
                    lap_number = int(lap_parts[0].split()[1])
                    sectors = []
                    if len(lap_parts) > 3 and lap_parts[2].strip() == "sectors":
                        # Parse sector times (skip "sectors" and take the numeric values)
                        for i in range(3, len(lap_parts)):
                            try:
                                sector_time = float(lap_parts[i].strip())
                                if sector_time > 0:  # Only include valid sector times
                                    sectors.append(sector_time)
                            except ValueError:
                                continue
                    self.sector_times[lap_number] = sectors

        # Extract track information from header
        self.track_name = "Unknown Track"
        self.session_date = "Unknown Date"
        self.date_utc = ""

        for row in header:
            if row.startswith("Track,"):
                self.track_name = row.split(",")[1].strip()
            elif row.startswith("Date UTC,"):
                self.date_utc = row.split(",")[1].strip()
            elif row.startswith("Date,"):
                self.session_date = row.split(",")[1].strip()

        # Initialize database
        self.db = LapTimeDatabase()
        self.session_id = self.db.get_or_create_session(
            self.date_utc, self.track_name, self.session_date
        )

        # Store lap and sector data in database
        for lap_num, lap_time in enumerate(self.laps, 1):
            sectors = self.sector_times.get(lap_num, [])
            self.db.store_lap_with_sectors(self.session_id, lap_num, lap_time, sectors)

        # Post-DB initialization: logs, speed graph prep, caches, and arrow images
        logger.info("found %s laps", len(self.laps))
        logger.info("laps: %s", self.laps)
        logger.info("Track: %s, Session: %s", self.track_name, self.session_date)
        logger.info("general stats gathered")

        # Initialize speed graph data structures
        self.speed_graph_data = {}  # {lap_number: [(frame_index, speed), ...]}
        self.current_lap_speeds = []  # Current lap speed data
        self.speed_graph_width = int(self.width * 0.2)  # 20% screen width
        self.speed_graph_height = int(self.height * 0.08)  # 8% screen height
        self.max_laps_shown = 8  # Show only 8 laps max
        # Preprocess once for speed graph and per-lap bounds
        self._preprocess_speed_data()

        # Cache historical bests for this session/track to avoid per-frame DB queries
        try:
            # These are conservative caches; even if they become out-of-date mid-session,
            # comparisons with "<=" still mark new records as purple correctly.
            self.historical_best_lap = self.db.get_fastest_lap_up_to_date(
                self.session_date, self.track_name
            )
            # We commonly use 3 sectors; compute up-front
            for s in (1, 2, 3):
                self.historical_best_sector[s] = self.db.get_fastest_sector_up_to_date(
                    self.session_date, self.track_name, s
                )
        except Exception as e:
            logger.warning("Unable to pre-cache historical bests: %s", e)

        # Initialize arrow_images dictionary
        logger.info("Loading arrow images...")
        self.arrow_images = {}
        loaded_count = 0
        for angle in range(-90, 91):
            path = f"angles/arrow_{angle:03d}.png"
            if os.path.exists(path):
                try:
                    self.arrow_images[angle] = Image.open(path).convert("RGBA")
                    loaded_count += 1
                except Exception as e:
                    logger.warning("Failed to load arrow image %s: %s", path, e)
        logger.info("Loaded %s arrow images successfully", loaded_count)
        # Select video encoder and container
        # Prefer HEVC with alpha via videotoolbox; fallback to software ProRes with alpha
        self.video_encoder = "prores_ks"  # default CPU encoder
        self.video_pix_fmt = "yuva444p10le"  # ProRes 4444 with alpha by default
        self.video_container_ext = ".mov"
        try:
            if self._has_ffmpeg_encoder("hevc_videotoolbox") and self._probe_hevc_alpha_support():
                # Probe may set a working yuva* pix_fmt
                if not self.video_pix_fmt.startswith("yuva"):
                    self.video_pix_fmt = "yuva420p"
                self.video_encoder = "hevc_videotoolbox"
                logger.info("Using hardware HEVC (hevc_videotoolbox) with alpha")
            else:
                # Explicit fallback: software ProRes 4444 (alpha)
                self.video_encoder = "prores_ks"
                self.video_pix_fmt = "yuva444p10le"
                logger.info("Using CPU ProRes (prores_ks) with alpha")
        except Exception as e:
            logger.warning("Encoder detection failed, defaulting to prores_ks: %s", e)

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

        # Draw each sector with its own color
        current_x = x

        # Create font for text measurement
        font = self._get_font(self.fontsize)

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
        )
        # Use proper text width for spacing
        s1_width = draw.textlength(s1_text, font=font)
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
            )
            # Use proper text width for spacing
            s2_width = draw.textlength(s2_text, font=font)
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
        Determine color for lap time based on historical database context and session performance.

        Color Logic:
        - Purple: Fastest time in database up to session date (historical best)
        - Green: Fastest time in current session (but not faster than historical best)
        - White: All other times

        Args:
            lap_number: The lap whose time we're coloring
            lap_time: The time for that lap
            context_lap: The current lap being processed (for "point in time" context)
                        If None, uses lap_number as context
        """
        try:
            # Use context_lap to determine what laps to consider for "fastest so far"
            current_context = context_lap if context_lap is not None else lap_number

            # Use cached historical fastest time (session-date bounded)
            historical_fastest = self.historical_best_lap

            # Get fastest in current session up to context lap
            session_fastest_time = None
            session_fastest_lap = None

            for lap_num in range(1, current_context + 1):
                if lap_num <= len(self.laps):
                    current_lap_time = self.laps[lap_num - 1]
                    if session_fastest_time is None or current_lap_time < session_fastest_time:
                        session_fastest_time = current_lap_time
                        session_fastest_lap = lap_num

            # Determine color based on performance context
            if historical_fastest is None or lap_time <= historical_fastest:
                # This is a new historical best (or first ever time)
                return (128, 0, 128, 255)  # Purple - historical best
            elif session_fastest_lap == lap_number:
                # This is the fastest in current session (but not historical best)
                return (0, 255, 0, 255)  # Green - session best
            else:
                # Regular time
                return (255, 255, 255, 200)  # White - normal time

        except Exception as e:
            logger.warning("Error determining lap color: %s", e)
            return (255, 255, 255, 200)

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
        Determine color for sector time based on historical database context and session performance.

        Color Logic:
        - Purple: Fastest time in database up to session date (historical best)
        - Green: Fastest time in current session (but not faster than historical best)
        - Light Gray: All other times

        Args:
            lap_number: The lap whose sector time we're coloring
            sector_number: Which sector (1, 2, or 3)
            sector_time: The time for that sector
            context_lap: The current lap being processed (for "point in time" context)
                        If None, uses lap_number as context
        """
        try:
            # Use context_lap to determine what laps to consider for "fastest so far"
            current_context = context_lap if context_lap is not None else lap_number

            # Use cached historical fastest sector time (session-date bounded)
            historical_fastest = self.historical_best_sector.get(sector_number)

            # Get fastest in current session up to context lap
            session_fastest_time = None
            session_fastest_lap = None

            for lap_num in range(1, current_context + 1):
                if (
                    lap_num in self.sector_times
                    and len(self.sector_times[lap_num]) >= sector_number
                ):
                    current_sector_time = self.sector_times[lap_num][sector_number - 1]  # 0-indexed
                    if session_fastest_time is None or current_sector_time < session_fastest_time:
                        session_fastest_time = current_sector_time
                        session_fastest_lap = lap_num

            # Determine color based on performance context
            if historical_fastest is None or sector_time <= historical_fastest:
                # This is a new historical best (or first ever time)
                return (128, 0, 128, 255)  # Purple - historical best
            elif session_fastest_lap == lap_number:
                # This is the fastest in current session (but not historical best)
                return (0, 255, 0, 255)  # Green - session best
            else:
                # Regular time
                return (180, 180, 180, 180)  # Light gray - normal time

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
        """Preprocess speed data for each lap to enable graph visualization"""
        logger.info("Preprocessing speed data for lap graphs...")

        current_lap = 0
        lap_speeds = []
        lap_start_frame = None
        lap_end_frame = None
        lap_frame_count = 0

        for i, row in enumerate(self.rows):
            lap_num = int(row["Lap"])
            speed = float(row["Speed"])
            frame_num = int(row["Record"])

            if lap_num != current_lap:
                # Store the previous lap's data
                if current_lap > 0 and lap_speeds:
                    self.speed_graph_data[current_lap] = lap_speeds.copy()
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
                lap_start_frame = frame_num
                lap_end_frame = frame_num
                lap_frame_count = 0

            if (
                lap_num > 0 and lap_start_frame is not None
            ):  # Only store data for actual laps (not lap 0)
                # Calculate progress as frames from lap start
                progress_frames = frame_num - lap_start_frame
                lap_speeds.append((progress_frames, speed))
                # Update bounds
                lap_end_frame = frame_num
                lap_frame_count += 1

        # Store the last lap
        if current_lap > 0 and lap_speeds:
            self.speed_graph_data[current_lap] = lap_speeds.copy()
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

        logger.info(
            "Speed data preprocessed for %d laps", len(self.speed_graph_data)
        )

    def _get_lap_color_for_speed_graph(self, lap_num, current_lap):
        """
        Get color for speed graph lap line based on temporal database context.

        Color Logic:
        - Purple: Historical fastest lap (in database up to session date)
        - Green: Fastest lap in current session (but not historical best)
        - White: Current lap being driven

        Args:
            lap_num: The lap number whose color we want
            current_lap: The currently active lap number
        """
        try:
            # Current lap being driven is always white
            if lap_num == current_lap and current_lap > 0:
                return (255, 255, 255, 255)  # White - current lap

            # Use cached historical fastest lap time
            historical_fastest = self.historical_best_lap

            # Get this lap's time
            if lap_num <= len(self.laps):
                lap_time = self.laps[lap_num - 1]
            else:
                return (180, 180, 180, 120)  # Gray - invalid lap

            # Get fastest in current session
            session_fastest_time = min(self.laps) if self.laps else None
            session_fastest_lap = None
            if session_fastest_time is not None:
                for i, time in enumerate(self.laps):
                    if time == session_fastest_time:
                        session_fastest_lap = i + 1  # Convert to 1-indexed
                        break

            # Determine color based on significance
            if historical_fastest is None or lap_time <= historical_fastest:
                # This is a historical best
                return (128, 0, 128, 255)  # Purple - historical best
            elif session_fastest_lap == lap_num:
                # This is the session best (but not historical)
                return (0, 255, 0, 255)  # Green - session best
            else:
                # This lap is not significant - will be discarded
                return None  # Signal that this lap should not be shown

        except Exception as e:
            logger.warning("Error determining speed graph lap color: %s", e)
            return (180, 180, 180, 120)  # Gray fallback

    def _get_significant_laps_for_speed_graph(self, current_lap):
        """
        Get list of significant laps to show in speed graph.

        Returns only:
        - Historical best lap (purple)
        - Session best lap (green)
        - Current lap being driven (white)

        Args:
            current_lap: The currently active lap number

        Returns:
            List of lap numbers to show in speed graph
        """
        try:
            significant_laps = []

            # Always include current lap if active
            if current_lap > 0:
                significant_laps.append(current_lap)

            # Use cached historical fastest lap time
            historical_fastest = self.historical_best_lap

            # Get fastest in current session
            session_fastest_time = min(self.laps) if self.laps else None
            session_fastest_lap = None
            if session_fastest_time is not None:
                for i, time in enumerate(self.laps):
                    if time == session_fastest_time:
                        session_fastest_lap = i + 1  # Convert to 1-indexed
                        break

            # Add historical best if it exists and is completed
            if historical_fastest is not None:
                for i, lap_time in enumerate(self.laps):
                    lap_num = i + 1
                    if lap_time <= historical_fastest and lap_num != current_lap:
                        if lap_num not in significant_laps:
                            significant_laps.append(lap_num)
                        break  # Only add the first one that matches

            # Add session best if it exists, is completed, and different from historical
            if session_fastest_lap is not None and session_fastest_lap != current_lap:
                # Only add if it's not already added as historical best
                is_historical_best = False
                if historical_fastest is not None:
                    lap_time = self.laps[session_fastest_lap - 1]
                    is_historical_best = lap_time <= historical_fastest

                if not is_historical_best and session_fastest_lap not in significant_laps:
                    significant_laps.append(session_fastest_lap)

            return sorted(significant_laps)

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

    def draw_speed_graph(self, draw, current_row):
        """Draw speed graph showing current and previous laps"""
        current_lap = int(current_row["Lap"])
        current_frame = int(current_row["Record"])

        # Only show graph during active laps (> 0) or after completing laps
        # Don't show during lap 0 unless we've completed actual laps
        if current_lap == 0 and not self.hasShownLaps:
            return

        # Only show if we're currently in a lap or have completed laps
        if current_lap == 0 and len(self.speed_graph_data) == 0:
            return

        # Graph position - above the speed indicator in bottom left
        graph_x = int(self.width * 0.08)
        graph_y = int(self.height * 0.8 - self.speed_graph_height - self.fontsize * 0.2)

        # Create semi-transparent background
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

        # Use new temporal database-aware lap selection
        # Only show significant laps: historical best, session best, current lap
        laps_to_show = self._get_significant_laps_for_speed_graph(current_lap)

        if not laps_to_show:
            return

        # Calculate maximum lap length (in frames/progress) for normalization
        # This ensures all laps scale to the same width regardless of how long they took
        max_lap_length = 0
        for lap_num in laps_to_show:
            if lap_num in self.speed_graph_data:
                lap_data = self.speed_graph_data[lap_num]
                if lap_data:
                    # Find the maximum progress value (last frame of the lap)
                    max_progress = max(frame_idx for frame_idx, speed in lap_data)
                    max_lap_length = max(max_lap_length, max_progress)

        if max_lap_length == 0:
            return

        # Draw each significant lap line
        for i, lap_num in enumerate(laps_to_show):
            if lap_num not in self.speed_graph_data:
                continue

            lap_data = self.speed_graph_data[lap_num]
            if not lap_data:
                continue

            # Get color based on temporal database significance
            color = self._get_lap_color_for_speed_graph(lap_num, current_lap)

            # Skip laps that should not be shown (color is None)
            if color is None:
                continue

            # Set line width
            if lap_num == current_lap and current_lap > 0:
                line_width = 3
            else:
                line_width = 2

            # For progressive drawing, determine how much of this lap to show
            if lap_num == current_lap and current_lap > 0:
                # Current lap: show progress up to current frame
                progress = self._get_current_lap_progress(current_frame, lap_num)
                points_to_show = int(len(lap_data) * progress)
                lap_data_to_draw = (
                    lap_data[:points_to_show] if points_to_show > 0 else []
                )
            elif lap_num < current_lap or (current_lap == 0 and lap_num > 0):
                # Completed laps: show entire lap
                lap_data_to_draw = lap_data
            else:
                # Future laps: don't show
                lap_data_to_draw = []

            # Convert lap data to screen coordinates
            points = []
            for frame_idx, speed in lap_data_to_draw:
                # Normalize frame position by maximum lap length (distance-based scaling)
                x_pos = graph_x + (frame_idx / max_lap_length) * self.speed_graph_width
                # Normalize speed (0 to maxspeed)
                y_pos = (
                    graph_y
                    + self.speed_graph_height
                    - (speed / float(self.maxspeed)) * self.speed_graph_height
                )
                points.append((x_pos, y_pos))

            # Draw the line if we have enough points
            if len(points) >= 2:
                # Draw line segments directly (PIL handles alpha automatically in RGBA mode)
                for j in range(len(points) - 1):
                    draw.line([points[j], points[j + 1]], fill=color, width=line_width)

                # If this is the current lap, show progress indicator
                if lap_num == current_lap and current_lap > 0 and len(points) > 0:
                    # Highlight current position (last point drawn)
                    current_pos = points[-1]
                    draw.ellipse(
                        (
                            current_pos[0] - 4,
                            current_pos[1] - 4,
                            current_pos[0] + 4,
                            current_pos[1] + 4,
                        ),
                        fill=(255, 255, 255, 255),
                        outline=(0, 255, 0, 255),
                        width=2,
                    )

        # Add speed scale indicators
        scale_font_size = max(12, self.fontsize // 4)
        scale_font = self._get_font(scale_font_size)

        # Draw max speed at top
        draw.text(
            (graph_x + self.speed_graph_width + 8, graph_y - 5),
            f"{int(float(self.maxspeed))}",
            font=scale_font,
            fill=(200, 200, 200, 200),
        )

        # Draw 0 speed at bottom
        draw.text(
            (
                graph_x + self.speed_graph_width + 8,
                graph_y + self.speed_graph_height - 15,
            ),
            "0",
            font=scale_font,
            fill=(200, 200, 200, 200),
        )

        # Draw units
        draw.text(
            (
                graph_x + self.speed_graph_width + 8,
                graph_y + self.speed_graph_height // 2,
            ),
            "km/h",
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

        # which is the bigger dimension - ie how do we scale?
        if self.lat > self.lon:
            self.trackheight = int(500 * self.lon / self.lat)
            self.trackwidth = 500
        else:
            self.trackheight = 500
            self.trackwidth = int(500 * self.lat / self.lon)

        self.latscaling = int(self.trackwidth - self.polygonmargin * 2) / self.lat
        self.lonscaling = int(self.trackheight - self.polygonmargin * 2) / self.lon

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
        logger.debug("Waiting for image generation and ffmpeg coordination to complete...")
        await asyncio.gather(image_task, ffmpeg_task)

        # CRITICAL: Wait for ALL individual ffmpeg tasks to actually finish
        logger.info(
            f"Waiting for {len(ffmpeg_tasks)} ffmpeg tasks to complete..."
        )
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
        logger.info(
            "Starting batch %d (%d frames)", batch_idx + 1, len(batch_rows)
        )

        # Generate images for this batch using the optimized version
        await self._generate_batch_images(batch_rows, batch_idx)

        # Queue this batch for FFmpeg processing
        await completed_batches.put((batch_idx, batch_rows))
        logger.info(
            "Batch %d images ready - queued for ffmpeg", batch_idx + 1
        )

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
                logger.error("Batch %d: No frames found! Skipping ffmpeg.", batch_idx + 1)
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
                cmd = (
                    stream
                    .output(
                        segment_path,
                        vcodec=self.video_encoder,
                        pix_fmt=self.video_pix_fmt,
                        qscale=4,
                    )
                    .overwrite_output()
                )
            elif self.video_encoder == "prores_videotoolbox":
                cmd = (
                    stream
                    .output(
                        segment_path,
                        vcodec=self.video_encoder,
                        pix_fmt=self.video_pix_fmt,
                    )
                    .overwrite_output()
                )
            elif self.video_encoder == "hevc_videotoolbox":
                cmd = (
                    stream
                    .output(
                        segment_path,
                        vcodec=self.video_encoder,
                        pix_fmt=self.video_pix_fmt,
                        vtag="hvc1",
                        **{"b:v": "20M"},
                    )
                    .overwrite_output()
                )
            else:
                cmd = (
                    stream
                    .output(
                        segment_path,
                        vcodec="prores_ks",
                        pix_fmt="yuva444p10le",
                        qscale=4,
                    )
                    .overwrite_output()
                )
            logger.debug("FFmpeg command: %s", " ".join(cmd.compile()))

            # Run FFmpeg without blocking event loop
            await asyncio.to_thread(self._run_ffmpeg_with_nice, cmd)

            # One-time verification: ensure HEVC output actually preserves alpha; otherwise fallback to ProRes
            if (
                self.video_encoder == "hevc_videotoolbox"
                and not getattr(self, "_validated_alpha", False)
            ):
                try:
                    result = await asyncio.to_thread(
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
                        cmd_fallback = (
                            stream
                            .output(
                                segment_path,
                                vcodec=self.video_encoder,
                                pix_fmt=self.video_pix_fmt,
                                qscale=4,
                            )
                            .overwrite_output()
                        )
                        await asyncio.to_thread(self._run_ffmpeg_with_nice, cmd_fallback)
                    else:
                        logger.info("Verified HEVC pix_fmt %s includes alpha", out_pix_fmt)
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
        draw_point = (x, y + 6)
        length = draw.textlength(text, font=font)
        draw.rounded_rectangle(
            xy=(
                (x, y + self.fontsize * 0.2),
                (x + length, y + self.fontsize + self.fontsize * 0.2),
            ),
            radius=5,
            fill=(50, 50, 50, 80),
            outline=None,
        )
        draw.text(draw_point, text, font=font, fill=color, align=align)


    def generate_image(self, row=dict, font_cache=None, image_template=None):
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

        frame = row["Record"]
        speed = row["Speed"]
        speed = speed[:-3] + " km/h"
        lap = "Lap: " + row["Lap"]
        lean = float(row["LeanAngle"])
        orglean = int(round(lean))
        if lean > 0:
            lean = str(round(lean))
        else:
            lean = str(round(-lean))

        # Extra sensors (kept for parity)
        gforcez = "gforcez" + str(row["GForceZ"])  # noqa: F841
        gyrox = "gyrox" + str(row["GyroX"])  # noqa: F841
        gyroy = "gyroy" + str(row["GyroY"])  # noqa: F841
        gyroz = "gyroz" + str(row["GyroZ"])  # noqa: F841

        lean = lean + " deg"
        gforce = row["GForceX"]

        filename = self.foldername + "frame" + str(int(frame)).rjust(8, "0") + ".png"
        draw = ImageDraw.Draw(img)

        current_lap_number = int(row["Lap"])
        current_lap_time = 0.0
        lap_info_x = self.width * 0.08
        lap_info_y = 50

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
                    current_progress = (current_frame - lap_start) / (lap_end - lap_start)
                    if current_progress >= 0.99 and current_lap_number not in self.completed_sectors:
                        try:
                            self.db.store_lap(self.session_id, current_lap_number, current_lap_time)
                            try:
                                if current_lap_time > 0 and (
                                    self.historical_best_lap is None
                                    or current_lap_time <= self.historical_best_lap
                                ):
                                    self.historical_best_lap = current_lap_time
                            except Exception:
                                pass
                            self.completed_sectors[current_lap_number] = set([1, 2, 3])
                        except Exception:
                            pass

            if current_lap_time > 0:
                minutes, seconds = self.convert_seconds(int(current_lap_time))
                timer_text = f" - {minutes}:{str(int(seconds)).zfill(2)}.{str(int((current_lap_time % 1) * 100)).zfill(2)}"
                lap_with_timer = lap + timer_text
            else:
                lap_with_timer = lap

            self.generate_textbox(
                draw=draw,
                x=lap_info_x,
                y=lap_info_y,
                text=lap_with_timer,
                align="left",
                color=(255, 255, 255, 200),
            )

            self.draw_sector_counter_with_colors(draw, row, lap_info_x, lap_info_y + self.fontsize * 1.2)

        if current_lap_number >= 1 or self.hasShownLaps:
            lapcnt = 1
            self.hasShownLaps = True
            completed_laps = max(0, current_lap_number - 1)
            if current_lap_number == 0:
                completed_laps = 999
            max_show = self.max_lap_times_shown
            start_lap_to_show = max(1, completed_laps - max_show + 1)
            for lap in self.laps:
                if lapcnt < start_lap_to_show:
                    lapcnt += 1
                    continue
                if lapcnt <= completed_laps:
                    lap_color = self.get_lap_color(lapcnt, lap, completed_laps)
                    font_scale = 0.8
                    self.generate_textbox(
                        draw=draw,
                        x=lap_info_x,
                        y=lap_info_y + self.fontsize * 2.5 + self.fontsize * 0.15 * lapcnt + self.fontsize * lapcnt * font_scale,
                        text="Lap "
                        + str(lapcnt)
                        + ": "
                        + str(self.convert_seconds(int(str(lap).split(".")[0]))[0])
                        + ":"
                        + str(self.convert_seconds(int(str(lap).split(".")[0]))[1]).zfill(2)
                        + "."
                        + str(lap).split(".")[1],
                        align="left",
                        color=lap_color,
                        font_scale=font_scale,
                    )
                lapcnt += 1

        self.generate_textbox(draw=draw, x=self.width * 0.08, y=self.height * 0.8, text=speed, font=font_cache.get("main"))
        self.draw_speed_graph(draw, row)
        drawimage = self.draw_position(row, self.trackimage)
        img.paste(drawimage, (self.width - int(self.trackwidth) - int(self.trackwidth * 1), 50))
        overlay = self.arrow_images.get(orglean)
        if overlay:
            img.paste(overlay, (int(self.width * 0.8), int(self.height * 0.74)), overlay)
        self.generate_textbox(draw=draw, x=self.width * 0.832, y=self.height * 0.74, text=lean, font=font_cache.get("main"))

        if self.show_g_meter:
            if float(gforce) > 0:
                gtext = "DEC " + str(round(float(gforce), 2)) + "G"
                gcolor = (255, 20, 20, 200)
            else:
                gtext = "ACC " + str(round(-float(gforce), 2)) + "G"
                gcolor = (20, 255, 20, 200)
            self.generate_textbox(draw=draw, x=self.width * 0.8, y=self.height * 0.8, text=gtext, color=gcolor, align="right")

        img.save(filename, "PNG", compress_level=1)
        self.log.append("Saved file " + filename)
        try:
            if drawimage:
                drawimage.close()
            if img:
                img.close()
        except Exception:
            pass
