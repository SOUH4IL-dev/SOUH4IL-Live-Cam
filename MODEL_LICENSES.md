# Model source and license evidence

Reviewed: 2026-12-05. No weights are included or redistributed by this notice.
This inventory records evidence; it is not legal advice or a commercial-use
authorization.

| Weight(s) | Download source used by this code | License evidence | Status |
| --- | --- | --- | --- |
| `inswapper_128.onnx`, `inswapper_128_fp16.onnx` | `SOUH4IL-dev/SOUH4IL-Live-Cam` on Hugging Face | InsightFace states that its pretrained models are for non-commercial research, and directs users to contact InsightFace for inswapper licensing. https://github.com/deepinsight/insightface#license | **Non-commercial unless separately licensed** |
| `buffalo_l/*` (`1k3d68`, `2d106det`, `det_10g`, `genderage`, `w600k_r50`) | `SOUH4IL-dev/SOUH4IL-Live-Cam` on Hugging Face | InsightFace Model Zoo states that all provided models are for non-commercial research. https://github.com/deepinsight/insightface/tree/master/model_zoo | **Non-commercial unless separately licensed** |
| `gfpgan-1024.onnx` | `SOUH4IL-dev/SOUH4IL-Live-Cam` on Hugging Face | GFPGAN source is Apache-2.0 with listed third-party exceptions, but this repository does not identify the exact source checkpoint, exporter, conversion terms, or a weight-specific grant for this ONNX file. https://github.com/TencentARC/GFPGAN | **Unverified** |
| `GPEN-BFR-256.onnx`, `GPEN-BFR-512.onnx` | `SOUH4IL-dev/SOUH4IL-Live-Cam` on Hugging Face; fallback URLs under `harisreedhar/Face-Upscalers-ONNX` | The fork contains no authoritative provenance chain or weight-specific license from the GPEN authors for these converted ONNX files. | **Unverified** |
| HairFastGAN candidate (not installed) | Official AIRI repository and model card: https://github.com/AIRI-Institute/HairFastGAN and https://huggingface.co/AIRI-Institute/HairFastGAN | Repository and model card identify MIT. Official prerequisites are Linux, Python 3.10, PyTorch 1.13.1+, NVIDIA CUDA/cuDNN; the complete shape+color path is reported as under one second on V100, not real-time video FPS. | **License identified; incompatible with the current Windows/Python 3.14/ONNX live runtime without a separately validated service/runtime** |
| Reference-driven facial-hair synthesis candidate | The official CVPR 2020 project describes beard/hair synthesis, but states that code, models and data are still “coming soon”: https://github.com/kyleolsz/hairgen | No official released weights or weight-specific license are available to validate or integrate. An older third-party PyTorch 0.4/Python 3.6 content-transfer implementation does not provide a sufficient current provenance/runtime basis. | **Unavailable — Beard control must remain disabled** |

Before any commercial release, replace every **Unverified** artifact with a
weight carrying an explicit compatible license and provenance record, and
obtain separate authorization for the InsightFace weights or replace them.
