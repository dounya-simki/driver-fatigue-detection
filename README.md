# Driver Fatigue & Drowsiness Detection

Real-time driver fatigue detection from a webcam. The application detects persons with **YOLOv8n**, extracts facial landmarks with **dlib** (68 points), computes the **eye aspect ratio (EAR)** per eye, and raises an alert when eyes stay closed longer than a time threshold. An optional **SVM** classifier (serialized with joblib) is included for frame-based fatigue prediction.

## Key features

- Real-time webcam capture via OpenCV
- Person detection with YOLOv8n (class 0 = person)
- Face detection and 68-point landmark extraction with dlib
- EAR eye-aspect-ratio computation per eye, averaged across both eyes
- Fatigue state machine: EAR below threshold for ≥ 3 s triggers **ALERT** and an audio warning
- Audio cooldown between alerts (5 s)
- ESC to quit the live window

## Tech stack

- Python 3.12
- OpenCV (`opencv-python`)
- dlib
- NumPy, SciPy
- scikit-learn / joblib (SVM classifier, StandardScaler)
- Ultralytics YOLOv8 (`ultralytics`, `yolov8n.pt`)
- Windows Multimedia API (`ctypes.windll.winmm`) for audio playback — Windows only

## Project structure

```
driver-fatigue-detection/
├── projet.py              # Main application (webcam capture + detection loop)
├── requirements.txt       # Python dependencies
├── README.md
├── .gitignore
├── yolov8n.pt             # YOLOv8n person detection model (tracked)
├── audoi.mp3              # Alert audio (tracked)
├── presentation.pptx      # Project presentation slides (tracked)
├── EXPLANATION_AR.md      # Arabic analysis of the project
├── detectefatigue.pkl     # SVM fatigue classifier — NOT tracked (see below)
└── shape_predictor_68_face_landmarks.dat  # dlib 68-point landmark predictor — NOT tracked
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`dlib` installs from source on Linux and may need build dependencies:

```bash
sudo apt-get install cmake build-essential
```

## Usage

Run the application:

```bash
python3 projet.py
```

Press **ESC** to quit. The live window draws status (`NORMAL` / `FATIGUE`), the fatigue score, bounding boxes around detected persons, and `ALERT!` when eyes stay closed long enough.

### Large model assets (not tracked)

Two large weight files are intentionally left out of git:

- `detectefatigue.pkl` (~174 MB) — trained SVM fatigue classifier
- `shape_predictor_68_face_landmarks.dat` (~96 MB) — dlib landmark predictor

Download them from your source of choice and place them next to `projet.py`; otherwise the app cannot load the models. `yolov8n.pt` (~6.5 MB) and `audoi.mp3` are tracked directly.

## Results / screenshots

No screenshots or benchmark results are included yet. Add result images here if you record them.

## Known issues & limitations

- Audio playback uses `ctypes.windll.winmm`, so alerts only work on Windows; the call raises `AttributeError` on Linux/macOS.
- `predict_fatigue()` is defined but not called in the detection loop. When called it fails: the scaler expects 16384 features (`64 × 64 × 4`), while a resized BGR frame yields 12288 (`64 × 64 × 3`).
- `cv2.VideoCapture(0, cv2.CAP_DSHOW)` uses the Windows DirectShow backend; on Linux `cv2.CAP_ANY` is more portable.
- `deletzip.py` referenced a missing source archive and was removed from the repository.