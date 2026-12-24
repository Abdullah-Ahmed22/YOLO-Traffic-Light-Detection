
HF_CLASS_MAPPING = {
    "go": "Green",
    "goForward": "Green",
    "goLeft": "Green",

    "stop": "Red",
    "stopLeft": "Red",

    "warning": "Yellow",
    "warningLeft": "Yellow"
}


def map_nano_class(class_name: str) -> str:
    """Return the normalized Nano class name."""
    return class_name.capitalize()


def map_medium_class(class_name: str) -> str:
    """Map LISA classes to three traffic light states."""
    return HF_CLASS_MAPPING.get(class_name, "Unknown")
