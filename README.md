# Hand Gesture App

## Run on Windows

Install Python 3.13, then double-click `run.bat` or run it from a terminal. The
launcher creates a project-local `.venv` if needed, installs the pinned runtime
dependencies, and starts the `hf_app` package. The camera and desktop-control features
require an interactive Windows session with webcam access.

## Project layout

```text
hf-app/
├── models/                 # MediaPipe model assets
├── src/hf_app/             # Application package and entry point
│   ├── controls/           # Gesture-driven desktop controls
│   └── detectors/          # Vision detector implementations
├── tests/                  # Automated tests
├── requirements.txt
└── run.bat
```

The app loads its MediaPipe model from `models/` at startup.

Run the focused layout check from PowerShell with:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests
```