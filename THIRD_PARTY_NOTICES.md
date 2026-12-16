# Third-party notices

blitzid's source code is MIT-licensed; see [LICENSE](LICENSE). Model
weights are NOT part of the repository or Docker images: they are
downloaded at runtime or pre-fetched into a separate models volume by
`scripts/download_models.py`, and carry their own upstream licenses
separate from blitzid's code license.

## Model weights

| Component | Use | License | Upstream |
|---|---|---|---|
| YuNet `face_detection_yunet_2026may.onnx` | face detection | MIT | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| SFace (`sface_2021dec.onnx`, upstream `face_recognition_sface_2021dec.onnx`) | face recognition | Apache-2.0 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) |
| FastFace Large 128 (`fastface_large_128.onnx`, upstream `model_fp32.onnx`) | age group / gender attributes | Apache-2.0 | [FastFace](https://huggingface.co/iFurySt/fastface) |
| MiniFASNetV2 (`minifasnet_v2.onnx`, upstream `2.7_80x80_MiniFASNetV2.onnx`) | passive anti-spoofing | Apache-2.0 | [MiniFASNet](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) via [ONNX export](https://github.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx) |
| DocAligner FastViT-T8 (`docaligner_fastvit_t8.onnx`, upstream `fastvit_t8_h_e_bifpn_256_fp32.onnx`) | document-corner fallback | Apache-2.0 | [DocAligner](https://github.com/DocsaidLab/DocAligner) / [DOCSAID release](https://docsaid.org/en/models/docaligner) |
| PP-OCR models (PP-OCRv6 small/medium detection/recognition, PP-OCR mobile classification) | text reading | Apache-2.0 | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) via [RapidOCR](https://github.com/RapidAI/RapidOCR) |

YuNet notice: Copyright (c) 2020 Shiqi Yu. The MIT text is reproduced in
[LICENSES/YuNet-MIT.txt](LICENSES/YuNet-MIT.txt).

Apache-2.0 components are licensed under the Apache License, Version
2.0; the full text is in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

FastFace attribution: FastFace (iFurySt), Apache-2.0. Model artifacts
at [iFurySt/fastface](https://huggingface.co/iFurySt/fastface) are
released under Apache-2.0. Upstream documents the public research
datasets behind its training manifests and their access terms; review
that provenance for your deployment.

DocAligner attribution: DocAligner model weights by DocsaidLab,
distributed under Apache-2.0; Community downloads including the
FastViT-T8 ONNX release permit commercial use. Upstream:
[DocsaidLab/DocAligner](https://github.com/DocsaidLab/DocAligner) and
[DOCSAID model page](https://docsaid.org/en/models/docaligner).

## Runtime libraries

- [OpenCV](https://opencv.org/) — Apache-2.0
- [ONNX Runtime](https://onnxruntime.ai) — MIT
- [NumPy](https://numpy.org) — BSD-3-Clause
- [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp) — Apache-2.0
- [RapidOCR](https://github.com/RapidAI/RapidOCR) — Apache-2.0
- [OpenVINO](https://github.com/openvinotoolkit/openvino) — Apache-2.0
- [pypdfium2](https://github.com/pypdfium2/pypdfium2) (PDFium) — BSD-3-Clause
- [psycopg](https://github.com/psycopg/psycopg) (libpq) — LGPL-3.0-only
- [psycopg-pool](https://github.com/psycopg/psycopg-pool) — LGPL-3.0-only

Python dependencies installed from PyPI carry their own metadata and
licenses; `pip`/`uv` package metadata is the source of truth for those.

## Website assets

- [JetBrains Mono](https://www.jetbrains.com/lp/mono/) — the bundled
  `web/app/static/fonts/jetbrains-mono-latin.woff2` is redistributed under
  the SIL Open Font License 1.1; the full text is in
  [LICENSES/OFL-1.1.txt](LICENSES/OFL-1.1.txt).
- [Scalar API Reference](https://github.com/scalar/scalar) — the pinned
  standalone bundle is downloaded at image build time and served locally
  under the MIT license; the full text is in
  [LICENSES/Scalar-MIT.txt](LICENSES/Scalar-MIT.txt).
