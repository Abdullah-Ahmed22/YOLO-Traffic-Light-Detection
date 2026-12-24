
import cv2
import time

from modules.image_processor import (
    process_image_nano,
    process_image_medium
)


def run_webcam_nano(model, conf=0.25, iou=0.5):

    _run_webcam(
        model,
        process_image_nano,
        conf,
        iou
    )


def run_webcam_medium(model, conf=0.25, iou=0.05):

    _run_webcam(
        model,
        process_image_medium,
        conf,
        iou
    )


def _run_webcam(model, processor, conf, iou):

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise ValueError("Cannot access webcam!")

    frame_count = 0
    start_time = time.time()

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            annotated, detections, summary = processor(
                model,
                frame,
                conf,
                iou
            )

            frame_count += 1

            elapsed = time.time() - start_time
            fps = frame_count / elapsed if elapsed > 0 else 0

            cv2.putText(
                annotated,
                f"FPS: {fps:.2f}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            cv2.imshow("Traffic Light Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
