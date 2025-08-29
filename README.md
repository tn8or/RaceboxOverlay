# Generate a transparent video file from a Racebox session

Quick start

- Requirements: Python 3.11+, ffmpeg (brew install ffmpeg on macOS)
- Setup (optional virtualenv recommended):
	- python -m venv .venv
	- source .venv/bin/activate
	- pip install -r requirements.txt
- Generate overlay for one CSV:
	- python cmdline.py /path/to/session.csv
	- Output: a transparent .mov next to the CSV (Apple ProRes 4444 with alpha or HEVC with alpha when supported)
- Process all CSVs placed in the local csv/ folder:
	- python process_all_csv.py
- Run tests:
	- pytest -q

VS Code tasks (make-like)

- Use Terminal -> Run Task and pick one of:
	- Racebox: Install Deps
	- Racebox: Process All CSVs
	- Racebox: Generate Overlay (prompts for CSV path)
	- Racebox: Generate Overlay (Preview, No Alpha) — faster HEVC hardware when available
	- Racebox: Run Tests

Details

So, I bought a Racebox Mini S, which is a nifty little lap timer for motorcycle use (in my case).
One of the ambitions from buying it was generating video overlay files to overlay on my gopro recordings.


# howto
## prep
install ffmpeg for your platform (apt install ffmpeg on debian/ubuntu, brew install ffmpeg on a mac, etc)
install the required Python modules (pip install -r requirements.txt)

## save Racebox session
Save your session from Racebox, with the following settings:
- Downlad Session -> CSV
- Select "Custom"
- Time column format: Local time
- Include session description header
- Include lap/sector times in header
- Enable bike mode

## create videofile from recording
```
python cmdline.py ../path/to/csv
```
Will analyze the csv file and create a .mov file of the same name, which will be a transparent Apple ProRes format.

Preview mode (no alpha)

- Set RB_PREVIEW_NO_ALPHA=1 to generate a fast preview without alpha:
	- On macOS: uses hevc_videotoolbox yuv420p in .mp4
	- On Windows/NVIDIA: uses hevc_nvenc yuv420p in .mp4 (if available), else libx265
	- Example (VS Code task provided): Racebox: Generate Overlay (Preview, No Alpha)
