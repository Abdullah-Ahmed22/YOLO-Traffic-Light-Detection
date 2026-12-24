# Traffic Light Detection

A Streamlit application for detecting traffic lights in images and videos. It draws a colored bounding box and confidence label for each detection, then summarizes detected red, yellow, and green lights.

## Features

- Run image detection with the fine-tuned YOLO Nano model or the YOLO26m model.
- Process uploaded videos and download the annotated result.
- Adjust the confidence and IoU thresholds in the sidebar.
- View detection details for images, including the normalized class, original model class, confidence, and bounding box.

## Requirements

- Python 3.10 or newer is recommended.
- The packages listed in `requirements.txt`.
- A local Nano weights file at `models/best.pt`.
- Internet access the first time YOLO26m is selected, so its weights can be downloaded from Hugging Face.

## Setup

From the project directory, create and activate a virtual environment, then install the dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.

Place the fine-tuned Nano model weights at `models/best.pt`. The app loads the medium model weights from the Hugging Face repository `dronefreak/lisa-yolo26m` when needed.

## Run

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. In the sidebar, choose a model, input type, and confidence and IoU thresholds. Upload a JPG, JPEG, or PNG for image detection, or an MP4, AVI, or MOV for video detection. Click the detection button to process it. For videos, the app shows processed frame and average FPS statistics and provides a download button for the annotated MP4.

## Project layout

```text
.
├── app.py                    # Streamlit interface
├── models/
│   └── best.pt               # Local fine-tuned Nano weights (required)
├── modules/
│   ├── class_mapping.py      # Maps model labels to traffic light states
│   ├── detector.py           # Runs YOLO predictions
│   ├── image_processor.py    # Draws boxes and image summaries
│   ├── model_loader.py       # Loads local and Hugging Face models
│   ├── video_processor.py    # Processes and writes video frames
│   └── webcam_processor.py   # Webcam processing helpers
├── requirements.txt
└── test_*.py                 # Small detection and image processor checks
```

## Notes

- The sidebar currently offers Webcam and Compare Both Models choices, but the Streamlit app only has processing flows for Image and Video and does not implement the comparison flow yet. `modules/webcam_processor.py` contains webcam helpers, but they are not connected to the UI.
- The Nano class names are normalized by capitalization. The medium model maps its LISA labels (`go`, `stop`, and `warning` variants) to Green, Red, and Yellow.
- Model inference runs on the device configured by Ultralytics; available hardware affects performance.
