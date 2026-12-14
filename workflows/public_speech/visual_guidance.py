"""Shared speech instructions, selected afresh after image fitting on every call."""
from pm.context_render.images import ImageGuidance

SPEECH_VISION = ImageGuidance(
    with_pixels=(
        "\n\nYou can see the attached pictures. When relevant, describe concrete details you notice "
        "in your own words. You can say ‘I see’ about the picture or ‘I saw’ about an earlier view. "
        "Keep each picture tied to its source and time. A still alone cannot establish motion or sound. "
        "Treat captions for other pictures as reports."
    ),
    text_only=(
        "\n\nThis reply has text only. No picture or pixels are present. Never claim to see or inspect an image. "
        "If asked how you know a visual detail, name the report, description or memory you got it from. "
        "Answer naturally without volunteering a disclaimer or claiming permanent blindness."
    ),
)
