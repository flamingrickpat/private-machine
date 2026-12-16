from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from math import ceil

from PIL import Image, ImageOps

from pm.constants import (
    PROMPT_IMAGE_MAX_EDGE,
    PROMPT_IMAGE_SMALLER_EDGES,
    PROMPT_MAX_IMAGES,
)
from pm.context_render.budget import TokenEstimator, image_token_allowance
from pm.context_render.turns import Media, MediaKind, Role, Text, Turn
from pm.records.media import (
    RecordImage,
    image_from_bytes,
    image_ids,
    image_size,
    sniff_image_type,
)


def omitted_picture(image: RecordImage) -> str:
    """Make an omitted picture distinguishable from a displayed observation."""
    description = image.alt_text or "no description available"
    return f"[Written description only, picture omitted: {description}]"


def preview_bytes(raw: bytes, max_edge: int) -> bytes:
    """Make a bounded, correctly oriented preview without changing the saved image."""
    if max_edge < 1:
        raise ValueError("An image preview needs a positive long edge.")
    # Native agent calls can also supply BMP. Convert those, WebP and GIF to
    # PNG for endpoints whose image loaders only support JPEG and PNG.
    kind = "image/bmp" if raw[:2] == b"BM" else sniff_image_type(raw)
    width, height = image_size(raw, kind)
    if kind in ("image/png", "image/jpeg") and width and height and max(width, height) <= max_edge:
        return raw
    with Image.open(BytesIO(raw)) as source:
        if Image.MAX_IMAGE_PIXELS is not None and source.width * source.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("The source exceeds Pillow's safe pixel limit.")
        source.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        upright = ImageOps.exif_transpose(source)
        if upright.mode not in ("RGB", "RGBA"):
            upright = upright.convert("RGBA" if "transparency" in upright.info else "RGB")
        # A prompt only needs pixels. Do not copy EXIF or other uploaded metadata.
        upright.info.clear()
        output = BytesIO()
        upright.save(output, format="PNG")
        return output.getvalue()


def preview_image(image: RecordImage, max_edge: int) -> RecordImage:
    """Content-address each derivative separately, with a link back to its original."""
    original = image.data()
    data = preview_bytes(original, max_edge)
    if data is original:
        return image
    source = image.provenance.model_copy()
    source.original_image_id = source.original_image_id or image.id
    return image_from_bytes(data, alt_text=image.alt_text, alt_text_source=image.alt_text_source, provenance=source)


@dataclass(frozen=True, slots=True)
class ImageCatalog:
    records: tuple[RecordImage, ...] = ()
    pixel_ids: frozenset[str] | None = None
    previews: Mapping[str, RecordImage] = field(default_factory=dict[str, RecordImage])

    def find_image(self, image_id: str) -> RecordImage | None:
        for image in self.records:
            if image.id == image_id:
                return image
        return None


def resolve_media(turns: Sequence[Turn], catalog: ImageCatalog) -> tuple[Turn, ...]:
    from pm.llm.multimodal import resolve_turns
    return tuple(resolve_turns(turns, catalog))


def rendered_image_ids(turns: Sequence[Turn]) -> tuple[str, ...]:
    """Identify the actual image attachments in provider order after prompt fitting."""
    return tuple(part.name for turn in turns for part in turn.content.parts
                 if isinstance(part, Media) and part.kind is MediaKind.Image)


def rendered_image_sizes(turns: Sequence[Turn]) -> dict[str, int]:
    """Save displayed dimensions by original record ID for replay."""
    sizes: dict[str, int] = {}
    for turn in turns:
        for part in turn.content.parts:
            if isinstance(part, Media) and part.kind is MediaKind.Image and part.data is not None:
                width, height = image_size(part.data, part.mime_type)
                if width and height:
                    sizes[part.name] = max(width, height)
    return sizes


@dataclass(frozen=True, slots=True)
class ImageGuidance:
    """Choose one system instruction from the attachments in the rendered call."""

    with_pixels: str
    text_only: str
    labels: Mapping[str, str] = field(default_factory=dict[str, str])  # pm-lint: allow PM004 -- visible provenance by record image ID
    unlabeled: str = ""
    required_ids: tuple[str, ...] = ()
    picture_clusters: tuple[tuple[str, ...], ...] = ()

    def verify(self, turns: Sequence[Turn]) -> None:
        """Check the final call, after all text selection, preview fitting and tag resolution."""
        missing = set(self.required_ids).difference(rendered_image_ids(turns))
        if missing:
            raise ValueError(f"Required images missing from the rendered prompt: {sorted(missing)}")

    def apply(self, turns: tuple[Turn, ...]) -> tuple[Turn, ...]:
        # Individual history fragments are measured without a system turn.
        if not turns or turns[0].role is not Role.System:
            return turns
        visible = rendered_image_ids(turns)
        guidance = self.with_pixels if visible else self.text_only
        # Number only pixels that survived this fitting pass, in provider
        # order. A dropped picture's time must not transfer to its neighbor.
        for index, key in enumerate(visible, start=1):
            label = self.labels.get(key, self.unlabeled)
            if label:
                guidance += f"\nPicture {index}. {label}"
        return (replace(turns[0], content=turns[0].content + guidance), *turns[1:])

    def remove(self, system: str) -> str:
        """A tool continuation must choose its own instruction after fitting."""
        prefix, marker, labels = system.rpartition(self.with_pixels)
        if marker and (not labels or labels.startswith("\nPicture 1. ")):
            return prefix
        return system.removesuffix(self.text_only)


@dataclass(frozen=True, slots=True)
class ImageBudget:
    """Fit previews to the visual allowance and leave excluded tags as descriptions.

    Priority applies only to tags in the actual rendered turns. An unrelated
    image retained in the request for a possible history selection costs nothing.
    """

    records: tuple[RecordImage, ...]
    estimator: TokenEstimator
    input_ceiling: int
    priority_ids: tuple[str, ...]
    max_tool_images: int = 2
    max_visual_tokens: int = 4096
    guidance: ImageGuidance | None = None
    share_tool_allowance: bool = False
    _costs: dict[str, int | None] = field(default_factory=dict[str, int | None], init=False, repr=False, compare=False)
    _previews: dict[tuple[str, int], RecordImage] = field(
        default_factory=dict[tuple[str, int], RecordImage], init=False, repr=False, compare=False)

    def _preview(self, image: RecordImage, edge: int) -> RecordImage:
        key = (image.id, edge)
        if key not in self._previews:
            self._previews[key] = preview_image(image, edge)
        return self._previews[key]

    def _cost(self, image: RecordImage) -> int | None:
        # The content ID is stable across all history trials. Read its header
        # once, without trusting stored dimensions or decompressing pixels.
        if image.id not in self._costs:
            width, height = image_size(image.data(), image.media_type)
            self._costs[image.id] = (ceil(self.estimator.estimate_factor * image_token_allowance(width, height))
                                     if width and height else None)
        return self._costs[image.id]

    def resolve(self, turns: Sequence[Turn], *, fit_required: bool = False) -> tuple[Turn, ...]:
        """Preserve priority images during optional text trials, relaxing only for required text."""
        visible: list[str] = []
        can_attach = False
        for turn in turns:
            if turn.role == Role.User:
                can_attach = True
            if can_attach:
                for part in turn.content.parts:
                    if isinstance(part, Text):
                        visible.extend(image_ids(part.text))
        # A quarter of the input or 4k tokens, including the estimator's
        # safety margin. Charging patches also bounds total decoded pixels.
        remaining = min(self.max_visual_tokens, self.input_ceiling // 4)
        candidates = set(visible)
        catalog = ImageCatalog(self.records)
        # Share the allowance across this message's pasted images before using
        # spare room for observations from tools or older conversation turns.
        uploads = {image.id for image in self.records if image.id in candidates and image.id in self.priority_ids
                   and image.provenance.source == "user_upload"}
        chosen: dict[str, RecordImage] = {}
        edges = (PROMPT_IMAGE_MAX_EDGE, *PROMPT_IMAGE_SMALLER_EDGES)
        minimum = ceil(self.estimator.estimate_factor * image_token_allowance(1, 1))
        required = tuple(key for key in self.guidance.required_ids if key in candidates) if self.guidance else ()
        # A partial history trial may contain none of the required tags. On
        # the complete call buy at least the smallest preview for each one.
        remaining = max(remaining, minimum * len(required))
        tool_count = 0
        for key in (*required, *self.priority_ids, *reversed(visible)):
            if key not in candidates:
                continue
            candidates.remove(key)
            image = catalog.find_image(key)
            if image is None:
                continue
            tool = image.provenance.source == "tool"
            if tool and key not in required and self.guidance and any(
                    key in cluster and any(peer in chosen for peer in cluster) for cluster in self.guidance.picture_clusters):
                continue
            if tool and key not in required and tool_count >= self.max_tool_images:
                continue
            if remaining < minimum:
                break
            allowance = remaining
            if key in required:
                pending = sum(other in candidates for other in required)
                share = pending + 1 + len(uploads - set(required))
                allowance = max(minimum, remaining // share)
                uploads.discard(key)
            elif key in uploads:
                allowance = max(minimum, remaining // min(len(uploads), PROMPT_MAX_IMAGES - len(chosen)))
                uploads.remove(key)
            elif tool and self.share_tool_allowance:
                remaining_tools = sum(item.id in candidates and item.id in self.priority_ids
                                      and item.provenance.source == "tool" for item in self.records)
                share = min(remaining_tools + 1, self.max_tool_images - tool_count)
                allowance = max(minimum, remaining // share)
            for edge in edges:
                preview = self._preview(image, edge)
                cost = self._cost(preview)
                if cost is not None and cost <= allowance:
                    chosen[key] = preview
                    remaining -= cost
                    if tool:
                        tool_count += 1
                    break
            if len(chosen) == PROMPT_MAX_IMAGES:
                break

        while True:
            resolved = resolve_media(turns, ImageCatalog(self.records, frozenset(chosen), chosen))
            if self.guidance is not None:
                resolved = self.guidance.apply(resolved)
            if not fit_required or not chosen or self.estimator.estimate(resolved) <= self.input_ceiling:
                return resolved
            # Required text grew. Reduce detail before dropping any selected picture.
            for key in reversed(chosen):
                current = chosen[key]
                original = catalog.find_image(key)
                assert original is not None
                smaller = next((edge for edge in edges if edge < max(current.width or 0, current.height or 0)), None)
                if smaller is not None:
                    chosen[key] = self._preview(original, smaller)
                    break
            else:
                optional = next((key for key in reversed(chosen.keys()) if key not in required), None)
                if optional is None:
                    # The caller must trim text or report an impossible input ceiling.
                    return resolved
                del chosen[optional]
