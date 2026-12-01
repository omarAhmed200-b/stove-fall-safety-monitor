# Stove & Fall Safety Monitor

A local Python project that detects a stove, monitors people near it, and identifies fall events from a webcam, image, image folder, or video. It needs no ROS, WSL, Docker, cloud service, or API key.

> **Safety warning:** This is an educational computer-vision prototype, not a certified safety device. It can miss events and make false alerts. Never use it as the only protection around children, heat, gas, or electricity.

## Project structure

```text
Stove_Fall_System/
├── Python_Codes/
│   ├── camera.py              # Live webcam entry point
│   ├── image.py               # One image or image-folder entry point
│   ├── video.py               # Recorded-video entry point
│   ├── integrated_monitor.py  # Shared detection and risk logic
│   └── download_models.py     # Downloads missing model files
├── Test_Images/               # Authorized synthetic test inputs
├── Models/                    # Local weights; ignored by Git
│   └── clip/
├── Results/                   # Generated annotated images; ignored by Git
├── Docs/
├── README.md
├── requirements.txt
└── .gitignore
```

`camera.py`, `image.py`, and `video.py` use the same `integrated_monitor.py`; no detection logic is duplicated.

## Models and logic

| Component | Purpose |
| --- | --- |
| YOLOv8s-World V2 | Finds the main stove/appliance using gas stove, gas cooker, electric stove, cooktop, and oven prompts. |
| YOLOv8n-Pose | Finds people and COCO body keypoints. |
| ByteTrack | Keeps person IDs stable for camera/video fall analysis. |
| CLIP ViT-B/32 | Text-encoding asset in the original YOLO-World model bundle. |

The existing stove selection, danger-zone geometry, pose analysis, tracking, fall thresholds, hand/ground proximity checks, and risk levels are preserved. A fall requires the existing upright-to-lying transition plus a sufficiently fast hip drop or height reduction and a short lying duration. The monitor does not determine age; it monitors every detected person.

## Requirements

- Windows 10/11 (primary target) or Ubuntu, 64-bit.
- Python **3.10 or 3.11**. Python 3.10 was used for local validation.
- Internet access for first-time package/model download.
- A webcam for live mode, or an image/video file.
- CPU works. An NVIDIA GPU is used automatically when PyTorch reports CUDA availability.

## Windows installation

1. Install Python 3.10 or 3.11 from [python.org](https://www.python.org/downloads/) and select **Add Python to PATH**.
2. Clone or extract this repository, then open **Command Prompt** in `Stove_Fall_System`.
3. Create and activate a virtual environment:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
```

Use `python` instead of `py -3` if the Python launcher is unavailable.

4. Install packages and download models:

```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python Python_Codes\download_models.py
```

5. Start the camera:

```bat
python Python_Codes\camera.py
```

## Ubuntu installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python Python_Codes/download_models.py
python Python_Codes/camera.py
```

If needed: `sudo apt install python3-venv`.

## Run each mode

Run these from the project root after activating `.venv`.

### Camera

Camera `0` is the default:

```bash
python Python_Codes/camera.py
```

For another camera, for example a USB camera:

```bash
python Python_Codes/camera.py --source 1
```

Press `Q` to quit or `R` to rescan for a stove.

### One image

```bash
python Python_Codes/image.py --source Test_Images/Generated_Synthetic/T03_stand_near_stove/T03_frame_001.jpg
```

The annotated image is written to `Results/integrated_<image-name>.jpg`.

### Entire Test_Images folder

```bash
python Python_Codes/image.py --source Test_Images --no-show
```

Without `--source`, `image.py` processes all of `Test_Images`. Use `--no-show` to avoid opening a window for every image.

### Video

```bash
python Python_Codes/video.py --source "C:\Users\Student\Videos\kitchen.mp4"
```

Use normal quoted paths on Ubuntu. Video mode displays annotated frames but does not currently write an annotated video file. Press `Q` to stop.

## Settings

All entry points accept these integrated-monitor options:

```bash
python Python_Codes/camera.py --imgsz 640 --stove-conf 0.20 --person-conf 0.25 --danger-depth 0.35 --warning-depth 0.65 --margin 0.25
```

| Option | Default | Meaning |
| --- | ---: | --- |
| `--source` | camera `0` | Camera number, image path, video path, or (for `image.py`) image folder. |
| `--imgsz` | `640` | YOLO inference resolution; lower is faster. |
| `--stove-conf` | `0.25` | Stove confidence threshold. Lower values can add false detections. |
| `--person-conf` | `0.35` | Pose/person confidence threshold. |
| `--danger-depth` | `0.65` | Red-zone depth relative to stove height; must be below warning depth. |
| `--warning-depth` | `1.20` | Yellow-zone depth relative to stove height. |
| `--margin` | `0.25` | Horizontal zone expansion relative to stove width. |
| `--no-show` | off | Run without an OpenCV window; helpful for an image folder. |

Zones depend on camera perspective. Check the red/yellow polygons in the real camera view before relying on them.

## Test images and results

`Test_Images/Generated_Synthetic/` holds the documented synthetic input images by scenario. They are generated images, not real photographs or video frames; see [Docs/test_images.md](Docs/test_images.md). Unclassified screenshots, alert captures, electrical-detection material, duplicates, and generated result images are excluded.

Generated image results go in `Results/`; Git ignores that folder's contents. Model files remain in `Models/` and are also ignored by Git.

## CPU and GPU

The program selects GPU `0` if `torch.cuda.is_available()` is true, otherwise CPU. Check it with:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If it is `False` on an NVIDIA system, install a CUDA-compatible PyTorch build from the official [PyTorch selector](https://pytorch.org/get-started/locally/) in this virtual environment, then reinstall the requirements.

## Common errors

| Problem | Solution |
| --- | --- |
| `python` or `py` is not recognized | Install Python 3.10/3.11 with Add Python to PATH, then reopen Command Prompt. |
| `No module named ultralytics` | Activate `.venv`, then run `python -m pip install -r requirements.txt`. |
| Missing model / incomplete CLIP | Run `python Python_Codes/download_models.py`; valid files in `Models/` are reused. |
| Camera cannot open | Close Teams/Zoom/browser camera users, grant Windows camera access, then try `--source 1`. |
| No stove found | Improve lighting/appliance visibility, lower `--stove-conf` carefully, then press `R`. |
| Processing is slow | Try `--imgsz 512`, or use an NVIDIA CUDA-enabled PyTorch installation. |
| Display-window error | Use `--no-show` for image/video processing or run in a desktop session. |

## References and limitations

- [Ultralytics YOLO](https://docs.ultralytics.com/) supplies YOLOv8 World, YOLOv8 Pose, and ByteTrack integration. Review its AGPL-3.0/enterprise licensing before commercial use.
- [OpenAI CLIP](https://github.com/openai/CLIP) supplies the ViT-B/32 asset; review its license and terms.
- The repository has no project-source license yet; the maintainer should choose one before external publication.

Limitations include lighting, occlusion, unusual stove designs, overlapping people, perspective-based zones, tracker resets, false fall postures, and detector bias. Static images cannot validate temporal fall detection. Maintain physical safeguards and adult supervision.

## AI assistance prompt

> Read this README as the source of truth. Help me install and run the Stove & Fall Safety Monitor on [Windows 10/11 or Ubuntu] with my [camera/image/video]. Give commands one at a time, use only the documented Python files and settings, ask for exact error output when a step fails, and do not suggest ROS, WSL, Docker, cloud services, or replacement models unless I request them.
