"""
Visual feature extraction for the BEEA-inspired UAV-ON wrapper.

Original BEEA uses precomputed panoramic visual features and object features from
Matterport3D-style datasets. UAV-ON instead receives live four-view RGB-D images
from AirSim cameras: front, left, right, and down. This module converts those raw
RGB-D observations into one `ViewFeature` per camera view.

The default `simple` mode is intentionally lightweight and training-free. It uses
image statistics and depth statistics so the rest of the v1 pipeline can run
without downloading models or calling external APIs. Optional `clip` and `caption`
modes are provided for later validation, but the first runnable v1 should work
with `simple` mode alone.
"""

import io
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from .types import UAVONState, VIEW_ORDER, ViewFeature


class VisualFeatureExtractor:
    """
    Extract per-camera visual summaries from a `UAVONState`.

    Args:
        mode: Feature extraction mode.
            - `simple`: no learned model; uses RGB/depth statistics only.
            - `clip`: optional CLIP similarity between target text and views.
            - `caption`: placeholder for future caption-based grounding.
        device: Optional torch device string for CLIP mode, such as `cuda:0` or
            `cpu`. If omitted, CLIP mode chooses CUDA when available.
        obstacle_threshold_m: Depth threshold in meters used to compute
            `ViewFeature.obstacle_ratio`. Pixels with depth less than or equal to
            this value are treated as close obstacles.

    Outputs:
        The main public method `extract(...)` returns a dictionary mapping each
        view name in `VIEW_ORDER` to a `ViewFeature` object.
    """

    SUPPORTED_MODES = ("simple", "clip", "caption")

    def __init__(self, mode: str = "simple", device: Optional[str] = None, obstacle_threshold_m: float = 5.0):
        if mode not in self.SUPPORTED_MODES:
            raise ValueError("mode must be one of {}; got {!r}".format(self.SUPPORTED_MODES, mode))
        if obstacle_threshold_m < 0.0:
            raise ValueError("obstacle_threshold_m must be non-negative")

        self.mode = mode
        self.device = device
        self.obstacle_threshold_m = float(obstacle_threshold_m)
        self._clip_model = None
        self._clip_processor = None

    def extract(self, state: UAVONState) -> Dict[str, ViewFeature]:
        """
        Extract visual features for all four UAV-ON camera views.

        Args:
            state: Structured UAV-ON state containing `rgb_views`, `depth_views`,
                and target text.

        Returns:
            A dictionary keyed by `front`, `left`, `right`, and `down`. Missing or
            malformed images/depths are tolerated; their statistics default to 0
            or None in the corresponding `ViewFeature`.
        """
        features = {}

        # Always build simple features first. Optional modes add extra semantic
        # information on top of this base so downstream modules can rely on the
        # same fields regardless of feature mode.
        for name in VIEW_ORDER:
            features[name] = self._simple_view_feature(
                name,
                state.rgb_views.get(name),
                state.depth_views.get(name),
            )

        if self.mode == "clip":
            self._attach_clip_scores(state, features)
        elif self.mode == "caption":
            self._attach_caption_scores(state, features)

        return features

    def _simple_view_feature(self, view_name: str, rgb: Any, depth: Any) -> ViewFeature:
        """
        Build a lightweight feature record for one camera view.

        Args:
            view_name: Name of the camera view, normally one of `VIEW_ORDER`.
            rgb: Raw RGB image. Supported forms include PIL image, bytes, numpy
                array, or list-like array data.
            depth: Raw depth image. Supported forms include numpy/list arrays,
                uint8 depth images from UAV-ON, or meter-valued float arrays.

        Returns:
            A `ViewFeature` containing brightness, contrast, optional depth
            min/mean/max, obstacle ratio, and a compact numeric embedding made from
            those simple statistics.
        """
        rgb_arr = self._rgb_array(rgb)
        brightness = float(rgb_arr.mean() / 255.0) if rgb_arr is not None else 0.0
        contrast = float(rgb_arr.std() / 255.0) if rgb_arr is not None else 0.0

        depth_arr = self._depth_meters(depth)
        if depth_arr is None:
            embedding = np.asarray([brightness, contrast, 0.0, 0.0], dtype=np.float32)
            return ViewFeature(view_name=view_name, brightness=brightness, contrast=contrast, embedding=embedding)

        # Remove invalid depth values before computing statistics. This prevents
        # NaN/inf pixels from poisoning the feature and scorer.
        valid_depth = depth_arr[np.isfinite(depth_arr)]
        if valid_depth.size == 0:
            embedding = np.asarray([brightness, contrast, 0.0, 0.0], dtype=np.float32)
            return ViewFeature(view_name=view_name, brightness=brightness, contrast=contrast, embedding=embedding)

        depth_min = float(np.min(valid_depth))
        depth_mean = float(np.mean(valid_depth))
        depth_max = float(np.max(valid_depth))
        obstacle_ratio = float(np.mean(valid_depth <= self.obstacle_threshold_m))

        # The simple embedding is not meant to be a final learned representation.
        # It gives graph/scorer/debug code a consistent numeric summary in v1.
        embedding = np.asarray([brightness, contrast, depth_mean / 100.0, obstacle_ratio], dtype=np.float32)

        return ViewFeature(
            view_name=view_name,
            embedding=embedding,
            brightness=brightness,
            contrast=contrast,
            depth_min=depth_min,
            depth_mean=depth_mean,
            depth_max=depth_max,
            obstacle_ratio=obstacle_ratio,
        )

    def _attach_clip_scores(self, state: UAVONState, features: Dict[str, ViewFeature]) -> None:
        """
        Attach optional CLIP target-view similarity scores in place.

        Args:
            state: Current UAV state. `state.target_text` is used as the CLIP text
                query and `state.rgb_views` provides the images.
            features: Existing per-view features from `_simple_view_feature`. This
                dictionary is modified in place.

        Returns:
            None. Each available view receives a CLIP `target_similarity` score and
            CLIP image embedding.

        Notes:
            This mode downloads/loads `openai/clip-vit-base-patch16` through
            Hugging Face if the model is not already cached. Keep v1 default mode
            as `simple` when a no-download smoke test is needed.
        """
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if self._clip_model is None:
            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device)
            self._clip_model.eval()
            self._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
            self.device = device

        pil_images = []
        names = []
        for name in VIEW_ORDER:
            img = self._pil_image(state.rgb_views.get(name))
            if img is not None:
                pil_images.append(img)
                names.append(name)

        if not pil_images:
            return

        # CLIP compares every image embedding against the single target text
        # embedding. The resulting cosine similarities become target-confidence
        # hints for candidate scoring and stopping.
        proc = self._clip_processor(text=[state.target_text or "target object"], images=pil_images, return_tensors="pt", padding=True)
        proc = {key: value.to(self.device) for key, value in proc.items()}

        with torch.no_grad():
            outputs = self._clip_model(**proc)
            image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=1, keepdim=True).clamp_min(1e-6)
            text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=1, keepdim=True).clamp_min(1e-6)
            sims = (image_embeds @ text_embeds.T).squeeze(-1).detach().cpu().numpy()

        for name, score, embedding in zip(names, sims, image_embeds.detach().cpu().numpy()):
            features[name].target_similarity = float(score)
            features[name].embedding = np.asarray(embedding, dtype=np.float32)

    def _attach_caption_scores(self, state: UAVONState, features: Dict[str, ViewFeature]) -> None:
        """
        Attach placeholder caption metadata in place.

        Args:
            state: Current UAV state. Included for interface symmetry with CLIP and
                future caption implementations.
            features: Existing per-view features. Modified in place.

        Returns:
            None.

        Notes:
            This is intentionally a placeholder. A future implementation can call a
            local caption model or an approved API, then compare captions to
            `state.target_text`. It should not be required for the first v1 run.
        """
        _ = state
        for name in VIEW_ORDER:
            features[name].caption = "caption model placeholder for {}".format(name)
            features[name].target_similarity = 0.0

    def _pil_image(self, value: Any) -> Optional[Image.Image]:
        """
        Convert a raw image value into an RGB PIL image.

        Args:
            value: Image-like object. Supported inputs are PIL images, encoded
                image bytes, numpy arrays, or list-like arrays.

        Returns:
            RGB `PIL.Image.Image`, or None if the input is missing/unusable.
        """
        if value is None:
            return None
        if isinstance(value, Image.Image):
            return value.convert("RGB")
        if isinstance(value, bytes):
            return Image.open(io.BytesIO(value)).convert("RGB")

        arr = np.asarray(value)
        if arr.size == 0 or arr.ndim < 2:
            return None

        # Convert grayscale/depth-like images to uint8 safely before PIL handles
        # mode conversion. RGB/RGBA arrays are also accepted here.
        arr = self._to_uint8_image_array(arr)
        return Image.fromarray(arr).convert("RGB")

    def _rgb_array(self, value: Any) -> Optional[np.ndarray]:
        """
        Convert a raw RGB input into a float32 numpy array.

        Args:
            value: Image-like object accepted by `_pil_image`.

        Returns:
            HxWx3 float32 RGB array in 0-255 scale, or None when unavailable.
        """
        image = self._pil_image(value)
        if image is None:
            return None
        return np.asarray(image.convert("RGB"), dtype=np.float32)

    def _depth_meters(self, value: Any) -> Optional[np.ndarray]:
        """
        Convert a raw depth image into meters.

        Args:
            value: Depth-like array. UAV-ON wrappers commonly treat uint8 depth as
                a 0-255 image mapped onto 0-100 meters. Float arrays with values
                already in meters are preserved.

        Returns:
            Float32 depth array in meters, or None if no depth is available.
        """
        if value is None:
            return None

        raw = np.asarray(value)
        if raw.size == 0:
            return None

        arr = raw.astype(np.float32)

        # Existing UAV-ON wrappers interpret uint8 depth images as 0..255 encoding
        # 0..100 meters. Use dtype first, because a uint8 image may have max <= 100
        # in a specific frame but still be encoded in 0..255 scale.
        if np.issubdtype(raw.dtype, np.integer):
            arr = arr / 255.0 * 100.0
        elif np.nanmax(arr) <= 1.0:
            # Some pipelines store normalized float depth in 0..1; map it to the
            # same 0..100 meter convention used by the existing wrappers.
            arr = arr * 100.0

        return arr

    def _to_uint8_image_array(self, arr: np.ndarray) -> np.ndarray:
        """
        Convert arbitrary image-like arrays into a PIL-compatible uint8 array.

        Args:
            arr: Numpy array representing grayscale, RGB, or RGBA image data.

        Returns:
            Uint8 array suitable for `Image.fromarray`.
        """
        if arr.dtype == np.uint8:
            return arr

        arr = arr.astype(np.float32)
        if arr.size == 0:
            return arr.astype(np.uint8)

        # If values look normalized, scale to display range. Otherwise clip to the
        # legal uint8 interval.
        if np.nanmax(arr) <= 1.0 and np.nanmin(arr) >= 0.0:
            arr = arr * 255.0
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
