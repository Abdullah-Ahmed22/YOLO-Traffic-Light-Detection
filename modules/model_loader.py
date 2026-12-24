from pathlib import Path
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
import streamlit as st

# @st.cache_data
def load_nano_model() -> YOLO:
    """
    Load the YOLOv8 nano model from the local path.
    """

    model_path = Path(__file__).resolve().parent.parent / "models" / "best.pt"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    return YOLO(str(model_path))

# @st.cache_data
def load_medium_model() -> YOLO:
    """
    Load the YOLOv8 medium model from the Hugging Face Hub.
    """

    weights = hf_hub_download(
        repo_id="dronefreak/lisa-yolo26m",
        filename="best.pt"
    )
    return YOLO(weights)