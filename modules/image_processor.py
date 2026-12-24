
import cv2

from modules.detector import (
    detect_with_nano,
    detect_with_medium
)


COLORS = {
    "Red": (0, 0, 255),
    "Yellow": (0, 255, 255),
    "Green": (0, 255, 0)
}


def _draw_detections(image, detections):

    annotated_image = image.copy()

    for detection in detections:

        x1, y1, x2, y2 = map(int, detection["bbox"])

        class_name = detection["class_name"]
        confidence = detection["confidence"]

        color = COLORS.get(class_name, (255, 255, 255))

        # Draw bounding box
        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        # Prepare label
        label = f"{class_name}: {confidence:.2f}"

        # Draw label
        cv2.putText(
            annotated_image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return annotated_image


def _get_summary(detections):

    summary = {
        "Red": 0,
        "Yellow": 0,
        "Green": 0
    }

    for detection in detections:

        class_name = detection["class_name"]

        if class_name in summary:
            summary[class_name] += 1

    return summary


def process_image_nano(model, image, conf=0.25, iou=0.05):
    """Process an image using YOLO Nano."""

    detections = detect_with_nano(
        model, image, conf, iou
    )

    annotated_image = _draw_detections(
        image, detections
    )

    summary = _get_summary(detections)

    return annotated_image, detections, summary


def process_image_medium(model, image, conf=0.25, iou=0.5):
    """Process an image using YOLO26m."""

    detections = detect_with_medium(
        model, image, conf, iou
    )

    annotated_image = _draw_detections(
        image, detections
    )

    summary = _get_summary(detections)

    return annotated_image, detections, summary
