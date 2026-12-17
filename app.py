import os
import subprocess
import tempfile
import time
import cv2
import gradio as gr
import numpy as np
import spaces
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_MAX_WIDTH = 640

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ============================================================
# LOAD DEPTH ANYTHING V2 (AT MODULE LEVEL FOR ZEROGPU)
# ============================================================
print(f"Loading {MODEL_ID}...")

image_processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID)
model.to(DEVICE)
model.eval()

print("Depth Anything V2 loaded successfully.")


# ============================================================
# STEREO STRENGTH CALCULATION (PYTHON + INSTANT JS)
# ============================================================
def compute_stereo_strength_summary(parallax_strength: float, focal_plane: float) -> str:
    p = float(parallax_strength)
    f = float(np.clip(focal_plane, 0.0, 1.0))

    far_shift_px = f * p
    near_shift_px = (1.0 - f) * p
    peak_shift_px = max(far_shift_px, near_shift_px)

    return (
        f"Peak Shift: ±{peak_shift_px:.2f} px  |  "
        f"Near (d→1): {near_shift_px:.2f} px  |  "
        f"Far (d→0): {far_shift_px:.2f} px  |  "
        f"Total Span: {p:.2f} px"
    )


STEREO_STRENGTH_JS = """
(p, f) => {
    const parallax = parseFloat(p) || 0;
    const focal = Math.min(1, Math.max(0, parseFloat(f) || 0));
    const farShift = focal * parallax;
    const nearShift = (1.0 - focal) * parallax;
    const peakShift = Math.max(farShift, nearShift);
    return `Peak Shift: ±${peakShift.toFixed(2)} px  |  Near (d→1): ${nearShift.toFixed(2)} px  |  Far (d→0): ${farShift.toFixed(2)} px  |  Total Span: ${parallax.toFixed(2)} px`;
}
"""


# ============================================================
# DEPTH ESTIMATION & STABILIZATION
# ============================================================
class DepthEstimator:
    def __init__(self, processor, depth_model, device, max_width=640):
        self.processor = processor
        self.model = depth_model
        self.device = device
        self.max_width = max_width

    def get_depth(self, frame_bgr, previous_depth=None, ema_alpha=0.85, p_bounds=None):
        h, w = frame_bgr.shape[:2]

        if self.max_width and w > self.max_width:
            scale = self.max_width / float(w)
            infer_w = self.max_width
            infer_h = max(1, int(round(h * scale)))
            infer_bgr = cv2.resize(frame_bgr, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
        else:
            infer_bgr = frame_bgr

        ih, iw = infer_bgr.shape[:2]
        rgb = cv2.cvtColor(infer_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)

        with torch.inference_mode():
            outputs = self.model(**inputs)
            post_processed = self.processor.post_process_depth_estimation(
                outputs,
                target_sizes=[(ih, iw)],
            )
            depth_raw = post_processed[0]["predicted_depth"].float().cpu().numpy()

        if depth_raw.shape != (h, w):
            depth_raw = cv2.resize(depth_raw, (w, h), interpolation=cv2.INTER_LINEAR)

        cur_min, cur_max = np.percentile(depth_raw[::4, ::4], [2, 98])
        if p_bounds is None:
            p_min, p_max = float(cur_min), float(cur_max)
        else:
            p_min = 0.9 * p_bounds[0] + 0.1 * float(cur_min)
            p_max = 0.9 * p_bounds[1] + 0.1 * float(cur_max)

        depth_norm = np.clip((depth_raw - p_min) / (p_max - p_min + 1e-8), 0.0, 1.0).astype(np.float32)

        if previous_depth is not None:
            depth_smooth = (ema_alpha * depth_norm) + ((1.0 - ema_alpha) * previous_depth)
        else:
            depth_smooth = depth_norm

        return depth_smooth.astype(np.float32), (p_min, p_max)


depth_estimator = DepthEstimator(
    processor=image_processor,
    depth_model=model,
    device=DEVICE,
    max_width=DEPTH_MAX_WIDTH,
)


# ============================================================
# STEREO WARPING & FORMAT SYNTHESIS
# ============================================================
def render_stereo_pair(frame, depth, parallax_strength, focal_plane, grid_x, grid_y):
    parallax = ((depth - focal_plane) * parallax_strength).astype(np.float32)

    left = cv2.remap(
        frame,
        (grid_x - parallax).astype(np.float32),
        grid_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    right = cv2.remap(
        frame,
        (grid_x + parallax).astype(np.float32),
        grid_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return left, right, parallax


def make_anaglyph(frame, depth, parallax_strength, focal_plane, grid_x, grid_y):
    left, right, parallax = render_stereo_pair(frame, depth, parallax_strength, focal_plane, grid_x, grid_y)
    anaglyph = np.empty_like(frame)
    anaglyph[:, :, 0] = right[:, :, 0]
    anaglyph[:, :, 1] = right[:, :, 1]
    anaglyph[:, :, 2] = left[:, :, 2]
    return anaglyph, parallax


def make_sbs(frame, depth, parallax_strength, focal_plane, grid_x, grid_y):
    left, right, parallax = render_stereo_pair(frame, depth, parallax_strength, focal_plane, grid_x, grid_y)
    return np.concatenate([left, right], axis=1), parallax


def make_depth_frame(depth, colormap_name="MAGMA"):
    depth_u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
    if colormap_name == "GRAYSCALE":
        return cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2BGR)
    cmap_map = {
        "MAGMA": cv2.COLORMAP_MAGMA,
        "INFERNO": cv2.COLORMAP_INFERNO,
        "VIRIDIS": cv2.COLORMAP_VIRIDIS,
    }
    return cv2.applyColorMap(depth_u8, cmap_map.get(colormap_name, cv2.COLORMAP_MAGMA))


# ============================================================
# DIRECT H.264 + AUDIO STREAMING WRITER
# ============================================================
class H264AudioStreamWriter:
    def __init__(self, output_path, original_video, width, height, fps, max_seconds=None):
        cmd = [
            "ffmpeg",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", f"{fps:.6f}",
            "-i", "pipe:0",
            "-i", original_video,
            "-map", "0:v:0",
            "-map", "1:a:0?",
        ]
        if max_seconds is not None and max_seconds > 0:
            cmd += ["-t", f"{max_seconds:.3f}"]

        cmd += [
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            output_path,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame_bgr):
        if self.proc.stdin:
            contiguous = np.ascontiguousarray(frame_bgr, dtype=np.uint8)
            self.proc.stdin.write(contiguous.tobytes())

    def close(self):
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
        stderr_out = ""
        if self.proc.stderr:
            stderr_out = self.proc.stderr.read().decode("utf-8", errors="replace")
            self.proc.stderr.close()
        ret = self.proc.wait()
        if ret != 0:
            last_err = stderr_out.strip().splitlines()[-1] if stderr_out.strip() else "unknown error"
            raise RuntimeError(f"FFmpeg failed ({ret}): {last_err}")


# ============================================================
# METRICS FORMATTING
# ============================================================
def format_metrics_text(
    mode_label: str,
    frames: int,
    elapsed_sec: float,
    peak_vram_mb: float,
    output_path: str,
    depth_means: list[float],
    depth_stds: list[float],
    parallax_abs_means: list[float] | None = None,
    parallax_abs_maxes: list[float] | None = None,
    parallax_strength: float | None = None,
    focal_plane: float | None = None,
) -> str:
    elapsed = max(1e-6, elapsed_sec)
    fps_eff = frames / elapsed
    ms_per_frame = (elapsed / max(1, frames)) * 1000.0
    size_mb = os.path.getsize(output_path) / (1024 * 1024) if os.path.exists(output_path) else 0.0

    mean_d = float(np.mean(depth_means)) if depth_means else 0.0
    std_d = float(np.mean(depth_stds)) if depth_stds else 0.0

    lines = [
        f"Format: {mode_label}",
        f"Frames: {frames}  |  Time: {elapsed:.2f}s  |  Throughput: {fps_eff:.2f} FPS ({ms_per_frame:.1f} ms/frame)",
        f"Peak VRAM: {peak_vram_mb:.1f} MB  |  Output Size: {size_mb:.2f} MB",
        f"Depth Mean: {mean_d:.4f}  |  Depth Std: {std_d:.4f}",
    ]

    if parallax_strength is not None and focal_plane is not None:
        lines.append(
            f"Config Strength: {compute_stereo_strength_summary(parallax_strength, focal_plane)}"
        )
    if parallax_abs_means:
        lines.append(
            f"Actual |Parallax| Mean: {float(np.mean(parallax_abs_means)):.2f} px  |  "
            f"Max: {float(np.max(parallax_abs_maxes)):.2f} px"
        )

    return "\n".join(lines)


# ============================================================
# SHARED SINGLE-FORMAT RUNNER
# ============================================================
def _run_single_format(
    mode: str,
    mode_label: str,
    input_video: str,
    max_seconds: int,
    ema_alpha: float,
    parallax_strength: float = 6.0,
    focal_plane: float = 0.45,
    colormap_name: str = "MAGMA",
):
    if input_video is None:
        raise gr.Error("Please upload or pick a sample video first.")

    max_seconds = int(max_seconds)
    ema_alpha = float(ema_alpha)
    parallax_strength = float(parallax_strength)
    focal_plane = float(focal_plane)

    output_dir = tempfile.mkdtemp(prefix=f"3dfy_{mode}_")
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        raise gr.Error("Could not open the video file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = 24.0 if (fps is None or fps <= 0) else float(fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise gr.Error("Invalid video dimensions.")

    max_frames = int(round(fps * max_seconds))
    actual_duration = max_frames / fps

    out_width = width * 2 if mode == "sbs" else width
    out_path = os.path.join(output_dir, f"{mode}_final.mp4")

    grid_x, grid_y = (
        np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        if mode in ("anaglyph", "sbs")
        else (None, None)
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    writer = H264AudioStreamWriter(out_path, input_video, out_width, height, fps, actual_duration)

    previous_depth = None
    p_bounds = None
    frame_number = 0
    depth_means = []
    depth_stds = []
    p_abs_means = []
    p_abs_maxes = []

    t_start = time.perf_counter()

    try:
        while frame_number < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            depth, p_bounds = depth_estimator.get_depth(
                frame,
                previous_depth=previous_depth,
                ema_alpha=ema_alpha,
                p_bounds=p_bounds,
            )
            previous_depth = depth

            depth_means.append(float(np.mean(depth)))
            depth_stds.append(float(np.std(depth)))

            if mode == "anaglyph":
                out_frame, parallax = make_anaglyph(
                    frame, depth, parallax_strength, focal_plane, grid_x, grid_y
                )
                abs_p = np.abs(parallax)
                p_abs_means.append(float(np.mean(abs_p)))
                p_abs_maxes.append(float(np.max(abs_p)))
            elif mode == "sbs":
                out_frame, parallax = make_sbs(
                    frame, depth, parallax_strength, focal_plane, grid_x, grid_y
                )
                abs_p = np.abs(parallax)
                p_abs_means.append(float(np.mean(abs_p)))
                p_abs_maxes.append(float(np.max(abs_p)))
            elif mode == "depth":
                out_frame = make_depth_frame(depth, colormap_name=colormap_name)
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            writer.write(out_frame)
            frame_number += 1
    finally:
        cap.release()
        writer.close()

    t_elapsed = time.perf_counter() - t_start
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024)
        if torch.cuda.is_available()
        else 0.0
    )

    metrics_str = format_metrics_text(
        mode_label=mode_label,
        frames=frame_number,
        elapsed_sec=t_elapsed,
        peak_vram_mb=peak_vram_mb,
        output_path=out_path,
        depth_means=depth_means,
        depth_stds=depth_stds,
        parallax_abs_means=p_abs_means if mode in ("anaglyph", "sbs") else None,
        parallax_abs_maxes=p_abs_maxes if mode in ("anaglyph", "sbs") else None,
        parallax_strength=parallax_strength if mode in ("anaglyph", "sbs") else None,
        focal_plane=focal_plane if mode in ("anaglyph", "sbs") else None,
    )

    print(f"\n--- {mode_label} Metrics ---\n{metrics_str}\n")
    return gr.update(value=out_path, label=f"Rendered Output — {mode_label}"), metrics_str


@spaces.GPU(duration=90)
def generate_anaglyph(input_video, parallax_strength, focal_plane, ema_alpha, max_seconds):
    return _run_single_format(
        mode="anaglyph",
        mode_label="Anaglyph 3D",
        input_video=input_video,
        max_seconds=max_seconds,
        ema_alpha=ema_alpha,
        parallax_strength=parallax_strength,
        focal_plane=focal_plane,
    )


@spaces.GPU(duration=90)
def generate_sbs(input_video, parallax_strength, focal_plane, ema_alpha, max_seconds):
    return _run_single_format(
        mode="sbs",
        mode_label="Side-by-Side 3D",
        input_video=input_video,
        max_seconds=max_seconds,
        ema_alpha=ema_alpha,
        parallax_strength=parallax_strength,
        focal_plane=focal_plane,
    )


@spaces.GPU(duration=75)
def generate_depth(input_video, colormap_name, ema_alpha, max_seconds):
    return _run_single_format(
        mode="depth",
        mode_label="Depth Map",
        input_video=input_video,
        max_seconds=max_seconds,
        ema_alpha=ema_alpha,
        colormap_name=colormap_name,
    )


# ============================================================
# NATIVE GRADIO THEME SETUP
# ============================================================
theme = gr.themes.Soft(
    primary_hue="cyan",
    secondary_hue="purple",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Space Grotesk"), "ui-sans-serif", "sans-serif"],
).set(
    button_primary_background_fill="linear-gradient(90deg, #00c2d1, #7b61ff)",
    button_primary_background_fill_hover="linear-gradient(90deg, #00a8b8, #6a52e0)",
    button_primary_text_color="white",
    block_radius="16px",
    block_border_width="1px",
)

# ============================================================
# INTERFACE DEFINITION
# ============================================================
with gr.Blocks(title="3D-FY", theme=theme) as demo:

    gr.Markdown(
        """
        # <div align="center">🎬 3D-FY</div>
        ### <div align="center">AI-powered 2D → 3D video conversion using Depth Anything V2</div>

        <div align="center">
            <code>Depth Anything V2</code>  • 
            <code>ZeroGPU</code>  • 
            <code>PyTorch</code>  • 
            <code>Single-Format GPU Rendering</code>
        </div>
        """
    )

    with gr.Row(equal_height=False):

        # Left Column: Shared Source Video + Format-Specific Settings Tabs
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### ⚙️ Source & Format Settings")

                gr.Markdown(
                    "**Choose your desired output format tab below (Anaglyph, Side-by-Side, or Depth Map), "
                    "adjust its settings, and click its Render button.**"
                )

                input_video = gr.Video(
                    label="Upload 2D Video",
                    sources=["upload"],
                )

                with gr.Tabs():
                    # Tab 1: Anaglyph Only
                    with gr.Tab("🔴🔵 Anaglyph"):
                        with gr.Row():
                            ana_parallax = gr.Slider(
                                minimum=1.0, maximum=18.0, value=6.0, step=0.5,
                                label="Parallax Strength (px)",
                            )
                            ana_focal = gr.Slider(
                                minimum=0.0, maximum=1.0, value=0.45, step=0.05,
                                label="Focal Plane",
                            )
                        ana_strength_box = gr.Textbox(
                            label="Calculated Stereo Depth Strength",
                            value=compute_stereo_strength_summary(6.0, 0.45),
                            interactive=False,
                        )
                        with gr.Row():
                            ana_ema = gr.Slider(
                                minimum=0.2, maximum=1.0, value=0.85, step=0.05,
                                label="Temporal EMA Alpha",
                            )
                            ana_seconds = gr.Slider(
                                minimum=3, maximum=15, value=8, step=1,
                                label="Clip Length (sec)",
                            )
                        ana_btn = gr.Button("🔴🔵 Render Anaglyph Only", variant="primary")

                    # Tab 2: Side-by-Side Only
                    with gr.Tab("👓 Side-by-Side"):
                        with gr.Row():
                            sbs_parallax = gr.Slider(
                                minimum=1.0, maximum=20.0, value=5.0, step=0.5,
                                label="Parallax Strength (px)",
                            )
                            sbs_focal = gr.Slider(
                                minimum=0.0, maximum=1.0, value=0.35, step=0.05,
                                label="Focal Plane",
                            )
                        sbs_strength_box = gr.Textbox(
                            label="Calculated Stereo Depth Strength",
                            value=compute_stereo_strength_summary(5.0, 0.35),
                            interactive=False,
                        )
                        with gr.Row():
                            sbs_ema = gr.Slider(
                                minimum=0.2, maximum=1.0, value=0.85, step=0.05,
                                label="Temporal EMA Alpha",
                            )
                            sbs_seconds = gr.Slider(
                                minimum=3, maximum=15, value=8, step=1,
                                label="Clip Length (sec)",
                            )
                        sbs_btn = gr.Button("👓 Render Side-by-Side Only", variant="primary")

                    # Tab 3: Depth Map Only
                    with gr.Tab("🌈 Depth Map"):
                        with gr.Row():
                            depth_cmap = gr.Dropdown(
                                choices=["MAGMA", "INFERNO", "VIRIDIS", "GRAYSCALE"],
                                value="MAGMA",
                                label="Depth Palette",
                            )
                            depth_ema = gr.Slider(
                                minimum=0.2, maximum=1.0, value=0.85, step=0.05,
                                label="Temporal EMA Alpha",
                            )
                        depth_seconds = gr.Slider(
                            minimum=3, maximum=15, value=8, step=1,
                            label="Clip Length (sec)",
                        )
                        depth_btn = gr.Button("🌈 Render Depth Map Only", variant="primary")

        # Right Column: Single Selected Output Viewer + Metrics
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### 📤 Selected Format Output & Metrics")

                output_video = gr.Video(
                    label="Rendered Output (None yet — choose a tab and render)",
                    format="mp4",
                )
                output_metrics = gr.Textbox(
                    label="Run Metrics",
                    lines=5,
                    interactive=False,
                    placeholder="Metrics for the rendered format will appear here...",
                )

    with gr.Accordion("ℹ️ How it works", open=False):
        gr.Markdown(
            """
            - **Parallax Strength** sets pixel shift amplitude (`(depth - focal_plane) * parallax_strength`).
            - **Focal Plane** (`0.0`–`1.0`) splits near vs. far shift around your convergence plane:
              - Near shift (`depth → 1.0`): `(1.0 - focal_plane) * parallax_strength`
              - Far shift (`depth → 0.0`): `focal_plane * parallax_strength`
            - **Temporal EMA Alpha** smooths per-frame depth across clips.
            - Clicking a format button renders **only that single format** and updates the output viewer right away.
            """
        )

    # Backup Example Section at the bottom
    gr.Examples(
        examples=[
            ["examples/avat.mp4"],
            ["examples/hob.mp4"],
            ["examples/nar.mp4"],
        ],
        inputs=[input_video],
        label="⚡ Quick demo clips (click to load, then pick a format tab & render)",
    )

    gr.Markdown(
        "<div align='center'><small>3D-FY · Depth Anything V2 on ZeroGPU</small></div>"
    )

    # Instant client-side JS updates (zero spinner, zero server queue)
    ana_parallax.change(
        fn=None,
        inputs=[ana_parallax, ana_focal],
        outputs=[ana_strength_box],
        js=STEREO_STRENGTH_JS,
        queue=False,
        show_progress="hidden",
    )
    ana_focal.change(
        fn=None,
        inputs=[ana_parallax, ana_focal],
        outputs=[ana_strength_box],
        js=STEREO_STRENGTH_JS,
        queue=False,
        show_progress="hidden",
    )

    sbs_parallax.change(
        fn=None,
        inputs=[sbs_parallax, sbs_focal],
        outputs=[sbs_strength_box],
        js=STEREO_STRENGTH_JS,
        queue=False,
        show_progress="hidden",
    )
    sbs_focal.change(
        fn=None,
        inputs=[sbs_parallax, sbs_focal],
        outputs=[sbs_strength_box],
        js=STEREO_STRENGTH_JS,
        queue=False,
        show_progress="hidden",
    )

    # Single-format GPU renders
    ana_btn.click(
        fn=generate_anaglyph,
        inputs=[input_video, ana_parallax, ana_focal, ana_ema, ana_seconds],
        outputs=[output_video, output_metrics],
        concurrency_limit=1,
    )
    sbs_btn.click(
        fn=generate_sbs,
        inputs=[input_video, sbs_parallax, sbs_focal, sbs_ema, sbs_seconds],
        outputs=[output_video, output_metrics],
        concurrency_limit=1,
    )
    depth_btn.click(
        fn=generate_depth,
        inputs=[input_video, depth_cmap, depth_ema, depth_seconds],
        outputs=[output_video, output_metrics],
        concurrency_limit=1,
    )

# ============================================================
# LAUNCH
# ============================================================
demo.queue(default_concurrency_limit=1)
demo.launch()