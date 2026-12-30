# 🎬 3D-FY — AI-Powered 2D-to-3D Video Converter

> Convert standard flat 2D videos into immersive stereoscopic 3D experiences using monocular depth estimation (Depth Anything V2), EMA temporal smoothing, asymmetric depth-smoothing hole filling, non-linear pop-out curves, and real-time GPU streaming.

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces/Madiy/3D-FY)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-blue)](https://www.kaggle.com/code/mohiadiy/3dfy-fixed)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<div align="center">
  <img src="assets/Original.gif" alt="3D-FY Demo Preview" width="75%">
</div>

<div align="center">
  <img src="assets/narcomp.gif" alt="3D-FY Demo Preview" width="75%">
</div>

<div align="center">
  <img src="assets/sbs.gif" alt="3D-FY Demo Preview" width="75%">
</div>

---

## 📌 About the Project

Most of human visual memory and historical cinema exists in flat 2D. Converting 2D media to true stereoscopic 3D has traditionally been a tedious, manual post-production process—requiring VFX teams to manually cut object masks frame-by-frame and paint background extensions.

**3D-FY** was born out of an exploration into computer vision and spatial computing: *Can we infer the 3D geometry of a scene from a single 2D camera lens and synthetically render a second perspective cleanly in real time?*

By pairing **Depth Anything V2** with EMA-stabilized depth normalization, **non-linear pop-out gamma shaping (`γ = 1.12`)**, **asymmetric depth smoothing** (for flare-free disocclusion handling), and sub-pixel differential warping, **3D-FY** dynamically extracts scene depth and synthesizes Left-Eye and Right-Eye perspectives on the fly. Whether you want to view content through classic Red-Cyan anaglyph glasses or submerge into a VR headset via Side-by-Side (SBS) stereo, this tool bridges flat screens with spatial reality.

---

## ⚡ What It Does

- **Monocular Depth Inference:** Powered by **Depth Anything V2** (`depth-anything/Depth-Anything-V2-Small-hf` via Hugging Face `transformers`) with width-capped inference (`DEPTH_MAX_WIDTH = 640`) and full-resolution stereo warping.
- **Temporal Depth Stability:** Dual-stage Exponential Moving Average (EMA) smoothing on both per-frame depth maps and strided 2nd–98th percentile normalization bounds (`stride = 4`) to minimize flickering and depth pumping.
- **Disocclusion Hole Filling (`asym_depth_smooth`):** Applies morphological disparity dilation (`3×3` ellipse) and horizontal-heavy asymmetric Gaussian smoothing (`15×5`, `σx=4.0, σy=1.0`, Sobel edge-blended at `0.85`) prior to warping—eliminating visible disocclusion holes, tears, and scanline flares without heavy inpainting compute.
- **Non-Linear Pop-Out Curve (`γ = 1.12`):** Applies a gentle power curve (`d^1.12`) to normalized depth before stereo warping—calming far background separation to reduce eye strain while giving near-foreground subjects stronger theatrical pop-out. *(Applied to Anaglyph & Side-by-Side; Depth Map stays raw EMA-smoothed.)*
- **Single-Format GPU Rendering:** Dedicated UI tabs for **Anaglyph (Red/Cyan)**, **Side-by-Side (SBS)**, and **Depth Map**—each running independently to save ZeroGPU quota and runtime.
- **Zero-Intermediate H.264/AAC Streaming:** Pipes raw `bgr24` frames directly into `ffmpeg` for single-pass H.264 (`yuv420p`) encoding with lossless original audio remuxing and no intermediate disk writes.
- **Live Telemetry & Metrics:** Tracks frames rendered, throughput (`FPS`, `ms/frame`), peak VRAM, output file size, depth distribution (`mean`/`std`), active gamma curve, and configured vs. actual pixel parallax.

---

## 🧬 How It Works (Architecture & Pipeline)

Synthesizing a realistic 3D perspective from a single image requires understanding depth disparity, parallax shifts, disocclusion transitions, and focal convergence.

### 🏛️ System Architecture Diagram

```mermaid
flowchart TD
    subgraph Input ["Input Stage"]
        A["Input 2D RGB Video"] --> B["Frame Extraction & Downscale (max 640w)"]
        A -->|"Audio Track"| H["FFmpeg Raw-Pipe Muxer (libx264 + AAC)"]
    end

    subgraph Processing ["Depth & Stereo Prep Engine"]
        B --> C["Depth Anything V2 (Small-hf)"]
        C -->|"Depth Map"| D["Strided Percentile Norm (2-98%, stride 4) + EMA (α=0.85)"]
        D -->|"Raw EMA Depth"| G3["Depth Map Visualization (MAGMA / INFERNO / VIRIDIS / GRAY)"]
        D --> P["Non-Linear Pop-Out Curve (γ = 1.12)"]
        P --> S["Asymmetric Depth Smoothing (3×3 dilate + 15×5 Gauss + Sobel blend 0.85)"]
        S --> E["Sub-Pixel Parallax & Focal Plane Shift"]
    end

    subgraph Compositing ["Single-Format Stereo Compositing"]
        E -->|"Left / Right Views"| F["cv2.remap (INTER_LINEAR, BORDER_REPLICATE)"]
        F --> G["Anaglyph (R/C) / Side-by-Side (2×W)"]
    end

    subgraph Output ["Final Output"]
        G -->|"bgr24 pipe:0"| H
        G3 -->|"bgr24 pipe:0"| H
        H --> I["Final 3D MP4 (yuv420p, crf 22) + Telemetry Metrics"]
    end

    style C fill:#00c2d1,stroke:#333,stroke-width:2px,color:#fff
    style P fill:#9b5de5,stroke:#333,stroke-width:2px,color:#fff
    style S fill:#7b61ff,stroke:#333,stroke-width:2px,color:#fff
    style H fill:#ff6b6b,stroke:#333,stroke-width:2px,color:#fff

```

### Key Stereo Enhancements
| Technique | Where It Runs | Effect |
| :--- | :--- | :--- |
| **Asymmetric Depth Smoothing** (`asym_depth_smooth`) | Anaglyph & SBS | Expands foreground disparity slightly and smooths horizontally across depth cliffs so `cv2.remap` turns hard disocclusion gaps into clean, flare-free micro-stretches. |
| **Non-Linear Pop-Out Curve** (`γ = 1.12`) | Anaglyph & SBS | Compresses far-background depth differences (less crosstalk / eye fatigue) while preserving and amplifying foreground-to-midground separation. |
| **Raw EMA Depth** | Depth Map Tab | Leaves the diagnostic depth visualization untouched (no dilation or gamma bias) for honest geometry inspection. |

---

## 📤 Output Formats

| Format | Output View | Default Stereo Settings (`app.py`) | Recommended Hardware / Use Case |
| :--- | :--- | :--- | :--- |
| **Anaglyph** | Red / Cyan Composite | `parallax=6.0`, `focal=0.45`, `ema=0.85`, `γ=1.12` | Standard screens with classic Red-Cyan 3D glasses |
| **Side-by-Side (SBS)** | Dual Parallel Stream (`2×W`) | `parallax=7.0`, `focal=0.35`, `ema=0.85`, `γ=1.12` | VR Headsets (Meta Quest, Apple Vision Pro, Google Cardboard) |
| **Depth Map** | Magma (default) / Inferno / Viridis / Grayscale | Raw EMA (`α=0.85`), no dilation or `γ` curve | Spatial debugging, 3D structure visualization |
---


## 📊 Performance Benchmarks

Benchmarked on the single-format Gradio ZeroGPU pipeline (`Depth Anything V2 Small-hf`, direct `ffmpeg` piping) with **`asym_depth_smooth`** and **`γ = 1.12`** enabled:

| Output Format | Frames | Total Time | Throughput | Latency | Peak VRAM | Output Size | Mean \|Parallax\| | Max \|Parallax\| | Config (`parallax` / `focal` / `γ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Side-by-Side (SBS)** | 312 | 28.78 s | **10.84 FPS** | 92.3 ms/frame | **201.0 MB** | 11.12 MB | 1.63 px | 4.20 px | `6.0 px` / `0.30` / `1.12` |
| **Anaglyph 3D** | 192 | 15.26 s | **12.58 FPS** | 79.5 ms/frame | **201.0 MB** | 3.91 MB | 2.99 px | 5.50 px | `10.0 px` / `0.45` / `1.12` |

> *Depth distribution:* SBS clip (`mean=0.3322`, `std=0.2724`) · Anaglyph clip (`mean=0.3960`, `std=0.2678`).  
> *Note on throughput:* Adding `asym_depth_smooth` (morphological dilation + `15×5` Gaussian blur + Sobel edge blend) and `γ = 1.12` shifts stereo warping slightly more toward CPU post-processing compared to raw `cv2.remap`, while keeping peak VRAM at a lightweight **201.0 MB**. Anaglyph runs ~16% faster than SBS since it encodes a single-width frame instead of double-width (`2×W`) video.

### Baseline vs. Enhanced (`asym_depth_smooth` + `γ = 1.12`)
| Metric | Baseline (Raw `cv2.remap`, 241 frames) | Enhanced (`asym_depth_smooth` + `γ = 1.12`) |
| :--- | :---: | :---: |
| **SBS Throughput** | 20.56 FPS (48.6 ms/frame) | 10.84 FPS (92.3 ms/frame) |
| **Anaglyph Throughput** | 23.22 FPS (43.1 ms/frame) | 12.58 FPS (79.5 ms/frame) |
| **Peak VRAM** | 224.4 MB | **201.0 MB** |
| **Disocclusion Holes / Flares** | Visible at depth cliffs | **Eliminated** (smooth micro-stretches) |

---

## 🖥️ Try It Yourself

### Option 1: Hugging Face Spaces (Live Interactive Demo)
Try the interactive web app directly in your browser without any setup:

👉 **[Launch 3D-FY on Hugging Face Spaces](https://huggingface.co/spaces/Madiy/3D-FY)**

> 📌 **Note on Processing Limits:**
> The Hugging Face Space runs on shared **ZeroGPU** infrastructure and caps video generation to **15 seconds** per run (single-format per click) to optimize GPU quota and latency. It also includes instant client-side calculation for stereo depth strength from your **Parallax** and **Focal Plane** sliders. For longer video processing, use the Kaggle Notebook below.

### Option 2: Full-Length Batch Processing (Kaggle Notebook)
For long-form videos, ablation testing (comparing hole-filling & pop-out methods), and full-length audio-synced exports, check out the **Kaggle Notebook**:

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/mohiadiy/3dfy-fixed)

- Runs the same **Depth Anything V2** + EMA stabilization pipeline with modular plug-in cells for hole-filling (`no_cross_bg` vs. `asym_depth_smooth`) and pop-out enhancement (`γ = 1.12`).
- Uses periodic garbage collection / CUDA cache clearing (`CLEANUP_EVERY_N_FRAMES = 300`) and non-blocking background `stderr` draining for safe long-video `ffmpeg` piping.
- Includes a modular `PipelineMetrics` tracker for side-by-side throughput and stereo shift analysis.

---

## 🛠️ Tech Stack

- **Model Architecture:** Depth Anything V2 (`AutoModelForDepthEstimation` / `transformers`)
- **Deep Learning Framework:** PyTorch
- **Computer Vision:** OpenCV (`cv2.remap`, `cv2.dilate`, `cv2.GaussianBlur`, `cv2.Sobel`), NumPy (Vectorized Grid Operations), Pillow
- **Audio/Video Processing:** FFmpeg (direct `bgr24` stdin piping, `libx264` + `aac`)
- **Web UI & Deployment:** Gradio, Hugging Face ZeroGPU (`spaces`)

---

## 🚀 Limitations & Future Scope

### Current Trade-Offs
- **Backward Warping (`cv2.remap`) + Asymmetric Smoothing:** While `asym_depth_smooth` eliminates visible holes and scanline flares at low-to-moderate parallax (`5–7 px`), extreme parallax shifts can still introduce subtle edge softness along sharp foreground silhouettes.
- **Complex Geometry:** Transparent surfaces (glass, water), stylized 2D/anime line art, and fast camera cuts can occasionally produce depth noise.

### Future Roadmap
- [x] **Lightweight Disocclusion Handling:** Implemented and validated `asym_depth_smooth` (disparity dilation + asymmetric horizontal blur) to remove holes and edge flares.
- [x] **Non-Linear Pop-Out Curve:** Added `γ = 1.12` depth curve for stronger near-subject pop-out with calmer backgrounds.
- [ ] **Forward Z-Buffer Splatting / GPU `grid_sample`:** Moving stereo warping onto GPU tensors to eliminate CPU–GPU round-trips and improve foreground–background occlusion ordering.
- [ ] **Neural Disocclusion Inpainting:** Integrating lightweight neural/temporal inpainting for ultra-wide-baseline stereo shifts.
- [ ] **Video-Aware Depth Models:** Exploring temporally consistent video depth backbones for smoother long sequences.
- [ ] **TensorRT / ONNX Optimization:** Exporting model graphs for real-time 60+ FPS processing on edge hardware.

---

## 📄 Research & Publications

This repository forms the practical implementation for an ongoing research paper examining monocular disparity translation and occlusion handling algorithms.

- **Paper Title:** *3D-FY: AI-Based 2D to 3D Video Conversion Using Monocular Depth Estimation*
- **Status:** *Under preparation for IEEE conference submission*

---

## 👤 Author

**Mohit Aditya**  
*B.Tech in Artificial Intelligence & Machine Learning*  
JB Institute of Technology, Dehradun

- 🔗 **LinkedIn:** [Mohit Aditya](https://www.linkedin.com/in/mohit-aditya-55506b255/)
- 💻 **GitHub:** [@Mohit485](https://github.com/Mohit485)
- 📝 **Notion Portfolio:** [Mohit's Workspace](https://app.notion.com/p/Mohit-Aditya-37ed29052bd9801d80adec7e68a77ef4?source=copy_link)

---

## 🙏 Acknowledgements

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) for the monocular depth estimation backbone.
- [Hugging Face](https://huggingface.co/) for ZeroGPU hosting infrastructure and `transformers`.
- [Kaggle](https://www.kaggle.com/) for free GPU hardware access.
