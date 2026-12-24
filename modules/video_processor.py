
import cv2
import time

from modules.image_processor import (
    process_image_nano,
    process_image_medium
)


def process_video_nano(model, video_path, output_path,
                       conf=0.25, iou=0.05):

    return _process_video(
        model, video_path, output_path,
        process_image_nano, conf, iou
    )


def process_video_medium(model, video_path, output_path,
                          conf=0.25, iou=0.05):

    return _process_video(
        model, video_path, output_path,
        process_image_medium, conf, iou
    )


def _process_video(model, video_path, output_path,
                   processor, conf, iou):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Cannot open video!")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path, fourcc, fps, (width, height)
    )

    frame_count = 0
    start_time = time.time()

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            annotated, detections, summary = processor(
                model, frame, conf, iou
            )

            frame_count += 1

            elapsed = time.time() - start_time
            current_fps = frame_count / elapsed if elapsed > 0 else 0

            cv2.putText(
                annotated,
                f"FPS: {current_fps:.2f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            writer.write(annotated)

    finally:
        cap.release()
        writer.release()

    return {
        "output_path": output_path,
        "processed_frames": frame_count,
        "average_fps": (
            frame_count / (time.time() - start_time)
            if frame_count else 0
        )
    }
