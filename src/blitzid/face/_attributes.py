"""Face attributes — age group and gender from face crops.

Wraps the FastFace age/gender model (MobileNetV3-Large, 128x128) behind
the package's engine conventions: ModelManager-backed weights with a
pinned digest, an optional shared detector, and plain frozen records
out. Preprocessing matches the model's reference implementation (bbox
crop with a 20% margin, 128x128, RGB, ImageNet normalization).

Age is reported as one of the bands in :data:`AGE_GROUPS`, derived from
the model's 0-100 age distribution; gender is ``"Male"`` or
``"Female"`` from the binary head. They are descriptive metadata, not
facts.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from blitzid._image import ImageInput, crop_with_padding, load_image
from blitzid._models import ModelManager
from blitzid.exceptions import BlitzIDError, ImageError, ModelError
from blitzid.face._face import Face
from blitzid.face.detector import FaceDetectorDNN

__all__ = [
    "AGE_GROUPS",
    "ATTRIBUTE_INPUT_SIZE",
    "GENDERS",
    "FaceAttributeReader",
    "FaceAttributes",
]

AttributeModelType = Literal["large", "small"]

_ATTRIBUTE_MODELS: Mapping[str, tuple[str, str, str, tuple[int, int]]] = (
    MappingProxyType(
        {
            # model_type: (filename, url, sha256, input size)
            "large": (
                "fastface_large_128.onnx",
                (
                    "https://huggingface.co/iFurySt/fastface/resolve/main/"
                    "models/fastface-large-128/model_fp32.onnx"
                ),
                "359532121277eed67423c91b1b68eb45fbb80e2f6172ce0605da423afc6dced8",
                (128, 128),
            ),
            "small": (
                "fastface_small_112.onnx",
                (
                    "https://huggingface.co/iFurySt/fastface/resolve/main/"
                    "models/fastface-small-112/model_fp32.onnx"
                ),
                "0c3981b6c6bc67f32eca6d2d7be70dd3d11aa636c6506b79234adf4bb52d0af5",
                (112, 112),
            ),
            # The upstream model_int8_static.onnx variants of both models
            # were evaluated and rejected: static INT8 quantization shifts
            # the age head by several bands on ID portraits (e.g. 50-59
            # read as 3-9 for large-int8 on the specimen) while gender is
            # unaffected. The fp32 small model keeps parity with large at
            # ~4.9 MB, so only the fp32 variants ship.
        }
    )
)

#: The default ("large") model's input shape, used by tests and by
#: callers that need the reference blob size.
ATTRIBUTE_INPUT_SIZE = (128, 128)

AGE_GROUPS = (
    "0-2",
    "3-9",
    "10-19",
    "20-29",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70+",
)
GENDERS = ("Male", "Female")
_FASTFACE_GENDER_LABELS = ("Female", "Male")
_AGE_GROUP_RANGES = (
    (0, 2),
    (3, 9),
    (10, 19),
    (20, 29),
    (30, 39),
    (40, 49),
    (50, 59),
    (60, 69),
    (70, 100),
)
_AGE_BIN_COUNT = 101

_CROP_MARGIN = 0.2
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class FaceAttributes:
    """Age group and gender predicted for one face.

    Attributes:
        bbox: The face's ``(x, y, w, h)`` box in image pixels.
        confidence: The detector's score for this face.
        age: Age band, e.g. ``"20-29"`` (one of :data:`AGE_GROUPS`).
        gender: ``"Male"`` or ``"Female"``.
        age_confidence: Probability mass of the predicted age band.
        gender_confidence: Softmax score of the predicted gender.
    """

    bbox: tuple[int, int, int, int]
    confidence: float
    age: str
    gender: str
    age_confidence: float
    gender_confidence: float


def to_blob(
    img: NDArray[np.uint8],
    bbox: tuple[int, int, int, int],
    input_size: tuple[int, int],
) -> NDArray[np.float32]:
    """Crop one face (20% margin) and build the model's input blob.

    Args:
        img: BGR image array.
        bbox: The face's ``(x, y, w, h)`` box in image pixels.
        input_size: The model's ``(width, height)`` input shape.

    Returns:
        ``(1, 3, H, W)`` float32 blob, ImageNet-normalized.
    """
    crop = crop_with_padding(img, bbox, _CROP_MARGIN)
    try:
        resized = cv2.resize(crop, input_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    except cv2.error as exc:
        raise ImageError(f"Attribute crop failed ({type(exc).__name__})") from exc
    normalized = (rgb - _MEAN) / _STD
    return np.ascontiguousarray(
        np.transpose(normalized, (2, 0, 1))[None], dtype=np.float32
    )


def _softmax(logits: NDArray[np.floating]) -> NDArray[np.float64]:
    """Softmax over one head's logits.

    Raises:
        ModelError: If the head produced no values or non-finite values.
    """
    values = np.asarray(logits, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ModelError("Model produced non-finite classifier logits")
    scores = np.exp(values - np.max(values))
    return np.asarray(scores / scores.sum(), dtype=np.float64)


def _winning(
    labels: tuple[str, ...], logits: NDArray[np.floating]
) -> tuple[str, float]:
    """Return the highest-scoring label and its softmax score."""
    scores = _softmax(logits)
    if scores.shape != (len(labels),):
        raise ModelError("Model produced malformed gender logits")
    best = int(np.argmax(scores))
    return labels[best], float(scores[best])


def _age_group(logits: NDArray[np.floating]) -> tuple[str, float]:
    """Aggregate the 0-100 age distribution into the winning age band."""
    scores = _softmax(logits)
    if scores.shape != (_AGE_BIN_COUNT,):
        raise ModelError("Model produced malformed age distribution")
    band_scores = [
        float(scores[low : high + 1].sum()) for low, high in _AGE_GROUP_RANGES
    ]
    best = int(np.argmax(band_scores))
    return AGE_GROUPS[best], band_scores[best]


class FaceAttributeReader:
    """Predicts age group and gender for every detected face.

    Args:
        detector: The ``FaceDetectorDNN`` supplying face boxes. An
            internal default is constructed when None.
        model_dir: Where the attribute weights live. Defaults to the
            supplied detector's models directory, else the default one.
        log_level: Logging level for the reader's logger.
        allow_downloads: Whether missing weights may be downloaded.
        model_type: Which FastFace variant to run — ``"large"`` (the
            accurate default) or ``"small"`` (MobileNetV3-Small,
            ~4.9 MB, highest throughput, parity on ID portraits). The
            upstream INT8 variants were evaluated and rejected: they
            shift the age head by several bands on ID portraits.

    Raises:
        BlitzIDError: On a bad parameter or weights that will not load.
    """

    def __init__(
        self,
        detector: FaceDetectorDNN | None = None,
        model_dir: Path | None = None,
        log_level: int = logging.INFO,
        allow_downloads: bool = True,
        model_type: AttributeModelType = "large",
    ) -> None:
        if model_type not in _ATTRIBUTE_MODELS:
            raise BlitzIDError(
                f"model_type must be one of {sorted(_ATTRIBUTE_MODELS)}, "
                f"got {model_type!r}"
            )
        self.model_type = model_type
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)
        self.detector = (
            detector
            if detector is not None
            else FaceDetectorDNN(
                model_dir=model_dir,
                log_level=log_level,
                allow_downloads=allow_downloads,
            )
        )
        if model_dir is None:
            model_dir = self.detector.model_manager.model_dir
        filename, url, sha256, input_size = _ATTRIBUTE_MODELS[model_type]
        self._input_size = input_size
        self.model_manager = ModelManager(
            model_dir,
            self.logger,
            allow_downloads=allow_downloads,
            filename=filename,
            url=url,
            sha256=sha256,
        )
        self.session = self.model_manager.load_session()
        outputs = self.session.get_outputs()
        if len(outputs) != 3:
            raise ModelError(
                "Expected 3 outputs (gender_logits, age_logits, age), got "
                f"{len(outputs)}"
            )
        names = [output.name for output in outputs]
        wanted = ("gender_logits", "age_logits", "age")
        if not all(name in names for name in wanted):
            raise ModelError("FastFace model is missing expected outputs")
        self._output_indices = [names.index(name) for name in wanted]
        self._input_name = self.session.get_inputs()[0].name

    def read(self, image_input: ImageInput) -> list[FaceAttributes]:
        """Predict attributes for every face in the image.

        Raises:
            ImageError: If the image cannot be loaded.
        """
        img = load_image(image_input, self.logger)
        faces, _, _ = self.detector.detect_from_array(img)
        return self.read_faces(img, faces)

    def read_faces(
        self, img: NDArray[np.uint8], faces: list[Face]
    ) -> list[FaceAttributes]:
        """Predict attributes for already-detected faces of a loaded image.

        Skips detection, so callers that ran the detector once reuse
        its result.

        Args:
            img: BGR image array the faces were detected in.
            faces: Detected faces of that image.
        """
        return [self._predict(img, face.bbox, face.confidence) for face in faces]

    def _predict(
        self,
        img: NDArray[np.uint8],
        bbox: tuple[int, int, int, int],
        confidence: float,
    ) -> FaceAttributes:
        """Run the age and gender heads for one face crop."""
        blob = to_blob(img, bbox, self._input_size)
        try:
            results = self.session.run(None, {self._input_name: blob})
            if len(results) < 3:
                raise ModelError("FastFace inference failed (incomplete outputs)")
            gender_logits = np.asarray(results[self._output_indices[0]])[0]
            age_logits = np.asarray(results[self._output_indices[1]])[0]
            age_value = float(
                np.asarray(results[self._output_indices[2]]).reshape(-1)[0]
            )
            if not math.isfinite(age_value) or not 0.0 <= age_value <= 100.0:
                raise ModelError("FastFace model produced an invalid age estimate")
            gender, gender_score = _winning(_FASTFACE_GENDER_LABELS, gender_logits)
            age, age_score = _age_group(age_logits)
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(
                f"FastFace inference failed ({type(exc).__name__})"
            ) from exc
        return FaceAttributes(
            bbox=bbox,
            confidence=confidence,
            age=age,
            gender=gender,
            age_confidence=round(age_score, 4),
            gender_confidence=round(gender_score, 4),
        )
