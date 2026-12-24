
import streamlit as st

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from modules.model_loader import (
    load_nano_model,
    load_medium_model
)

from modules.image_processor import (
    process_image_nano,
    process_image_medium
)

import tempfile
import os

from modules.video_processor import (
    process_video_nano,
    process_video_medium
)

@st.cache_resource
def get_nano_model():
    return load_nano_model()


@st.cache_resource
def get_medium_model():
    return load_medium_model()


st.set_page_config(
    page_title="Traffic Light Detection",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Traffic Light Detection System")

st.sidebar.title("Configuration")

# Detection Mode
detection_mode = st.sidebar.radio(
    "Detection Mode",
    ["Single Model", "Compare Both Models"]
)

# Model Selection
if detection_mode == "Single Model":

    selected_model = st.sidebar.selectbox(
        "Select Model",
        ["YOLO Nano", "YOLO26m"]
    )

else:
    selected_model = "Both Models"

# Input Source
input_source = st.sidebar.radio(
    "Input Source",
    ["Image", "Video", "Webcam"]
)

# Thresholds
conf = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)

iou = st.sidebar.slider(
    "IoU Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

st.write("### Selected Configuration")

col1, col2, col3 = st.columns(3)

col1.metric("Mode", detection_mode)
col2.metric("Model", selected_model)
col3.metric("Input", input_source)




# ==============================
# IMAGE DETECTION
# ==============================

if input_source == "Image":

    st.divider()
    st.header("Image Detection")

    uploaded_image = st.file_uploader(
        "Upload a Traffic Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        # Read uploaded image
        pil_image = Image.open(uploaded_image).convert("RGB")

        image_rgb = np.array(pil_image)

        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR
        )

        st.subheader("Original Image")

        st.image(image_rgb, use_container_width=True)

        if st.button("Run Detection", type="primary"):

            with st.spinner("Loading model and detecting..."):

                # Select model and processor
                if selected_model == "YOLO Nano":

                    model = get_nano_model()

                    annotated, detections, summary = process_image_nano(
                        model,
                        image_bgr,
                        conf,
                        iou
                    )

                elif selected_model == "YOLO26m":

                    model = get_medium_model()

                    annotated, detections, summary = process_image_medium(
                        model,
                        image_bgr,
                        conf,
                        iou
                    )

            st.success("Detection completed!")

            # Display annotated image
            annotated_rgb = cv2.cvtColor(
                annotated,
                cv2.COLOR_BGR2RGB
            )

            st.subheader("Detection Results")

            st.image(
                annotated_rgb,
                use_container_width=True
            )

            # Display summary
            st.subheader("Detection Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric("Red Lights", summary["Red"])
            col2.metric("Yellow Lights", summary["Yellow"])
            col3.metric("Green Lights", summary["Green"])

            # Display detection details
            st.subheader("Detection Details")

            if detections:

                df = pd.DataFrame([
                    {
                        "Class": d["class_name"],
                        "Original Class": d["original_class"],
                        "Confidence": round(d["confidence"], 4),
                        "Bounding Box": d["bbox"]
                    }
                    for d in detections
                ])

                st.dataframe(
                    df,
                    use_container_width=True
                )

            else:
                st.info("No traffic lights detected.")


# ==============================
# VIDEO DETECTION
# ==============================

elif input_source == "Video":

    st.divider()
    st.header("Video Detection")

    uploaded_video = st.file_uploader(
        "Upload a Traffic Video",
        type=["mp4", "avi", "mov"]
    )

    if uploaded_video is not None:

        video_bytes = uploaded_video.getvalue()

        st.subheader("Original Video")

        st.video(video_bytes)

        if st.button("Run Video Detection", type="primary"):

            input_path = None
            output_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_input:

                    temp_input.write(video_bytes)
                    input_path = temp_input.name

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:

                    output_path = temp_output.name

                with st.spinner("Processing video..."):

                    if selected_model == "YOLO Nano":

                        model = get_nano_model()

                        result = process_video_nano(
                            model,
                            input_path,
                            output_path,
                            conf,
                            iou
                        )

                    elif selected_model == "YOLO26m":

                        model = get_medium_model()

                        result = process_video_medium(
                            model,
                            input_path,
                            output_path,
                            conf,
                            iou
                        )

                st.success("Video processing completed!")

                # Display processed video
                with open(output_path, "rb") as video_file:
                    processed_video = video_file.read()

                st.subheader("Processed Video")

                st.video(processed_video)

                # Display statistics
                st.subheader("Video Statistics")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Processed Frames",
                    result["processed_frames"]
                )

                col2.metric(
                    "Average FPS",
                    f'{result["average_fps"]:.2f}'
                )

                st.download_button(
                    "Download Processed Video",
                    data=processed_video,
                    file_name="traffic_detection.mp4",
                    mime="video/mp4"
                )

            except Exception as e:
                st.error(f"Video processing failed: {e}")

            finally:
                for path in [input_path, output_path]:
                    if path and os.path.exists(path):
                        os.remove(path)
