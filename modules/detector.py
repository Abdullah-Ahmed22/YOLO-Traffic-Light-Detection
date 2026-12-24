from ultralytics import YOLO

# def detect_with_nano(model: YOLO, image: str, conf=0.25, iou=0.5) -> YOLO:
#     """Run traffic light detection using the fine-tuned YOLO Nano model."""

#     results = model.predict(
#         source=image,
#         conf=conf,
#         iou=iou,
#         verbose=False
#     )

#     return results[0]


# def detect_with_medium(model: YOLO, image: str, conf=0.25, iou=0.5) -> YOLO:
#     """Run traffic light detection using the pretrained YOLO26m model."""

#     results = model.predict(
#         source=image,
#         conf=conf,
#         iou=iou,
#         verbose=False
#     )

#     return results[0]




from modules.class_mapping import (
    map_nano_class,
    map_medium_class
)


def _run_detection(model, image, class_mapper, conf, iou):

    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        verbose=False
    )

    result = results[0]
    detections = []

    for box in result.boxes:

        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        class_name = result.names[class_id]
        normalized_class = class_mapper(class_name)

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append({
            "class_id": class_id,
            "original_class": class_name,
            "class_name": normalized_class,
            "confidence": confidence,
            "bbox": [x1, y1, x2, y2]
        })

    return detections


def detect_with_nano(model, image, conf=0.25, iou=0.05):
    """Detect traffic lights using fine-tuned YOLO Nano."""

    return _run_detection(
        model,
        image,
        map_nano_class,
        conf,
        iou
    )


def detect_with_medium(model, image, conf=0.25, iou=0.5):
    """Detect traffic lights using pretrained YOLO26m."""

    return _run_detection(
        model,
        image,
        map_medium_class,
        conf,
        iou
    )

