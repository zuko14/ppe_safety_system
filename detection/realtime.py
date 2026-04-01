"""
detection/realtime.py
─────────────────────────────────────────────────────────────────────────────
Real-time PPE Safety Compliance Detection Pipeline

Architecture:
  OpenCV VideoCapture  →  Frame
  Frame preprocessing  →  Tensor
  Faster R-CNN inference  →  boxes / labels / scores
  Safety logic         →  WorkerStatus list
  OpenCV drawing       →  Annotated frame on screen

Run:
    python detection/realtime.py
    python detection/realtime.py --source demo.mp4
    python detection/realtime.py --source 0 --weights weights/best.pth
"""

import sys
import os
import time
import argparse
import threading
import queue
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from config import (
    VIDEO_SOURCE, CONFIDENCE_THRESHOLD, NMS_IOU_THRESHOLD,
    DISPLAY_WIDTH, DISPLAY_HEIGHT,
    ALERT_FLASH_FRAMES,
    WEIGHTS_DIR, CLASSES,
)
from models.ppe_model      import build_model, load_checkpoint
from detection.safety_logic import Detection, analyse_frame, build_alert_summary, FlashingAlert
from utils.visualization    import annotate_frame

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ─── Image Preprocessing ──────────────────────────────────────────────────────
# Torchvision detection models expect a list of normalised float tensors [C,H,W]
# with pixel values in [0, 1].

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def preprocess_frame(frame: np.ndarray) -> torch.Tensor:
    """
    BGR frame (numpy) → normalised RGB tensor [3, H, W].
    """
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil   = Image.fromarray(rgb)
    tensor = TF.to_tensor(pil)           # [3,H,W], float32 in [0,1]
    tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
    return tensor


# ─── Detector Class ───────────────────────────────────────────────────────────

class PPEDetector:
    """
    Wraps the Faster R-CNN model for single-frame inference.

    Thread-safe: the model is loaded once; .detect() can be called from
    a background thread using the async interface.
    """

    def __init__(self, weights_path: str, device: str = "auto",
                 conf_thresh: float = CONFIDENCE_THRESHOLD,
                 nms_thresh:  float = NMS_IOU_THRESHOLD):

        self.conf_thresh = conf_thresh
        self.nms_thresh  = nms_thresh

        # ── Device ──────────────────────────────────────────────────────────
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        log.info(f"PPEDetector: using device '{self.device}'")

        # ── Model ────────────────────────────────────────────────────────────
        self.model = build_model()
        if weights_path and os.path.exists(weights_path):
            load_checkpoint(self.model, weights_path, device=self.device)
        else:
            log.warning(
                f"  Weights not found at '{weights_path}'. "
                "Running with UNTRAINED weights (for smoke-testing only)."
            )
        self.model.to(self.device)
        self.model.eval()

        # Warm up (first forward pass is slow due to JIT compilation)
        log.info("Warming up model ...")
        dummy = torch.rand(3, 480, 640).to(self.device)
        with torch.no_grad():
            self.model([dummy])
        log.info("Model ready.")

    @torch.no_grad()
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run inference on a single BGR frame.

        Returns:
            list of Detection objects above conf_thresh
        """
        tensor = preprocess_frame(frame).to(self.device)
        outputs = self.model([tensor])
        output  = outputs[0]

        boxes   = output["boxes"].cpu().numpy()
        scores  = output["scores"].cpu().numpy()
        labels  = output["labels"].cpu().numpy()

        detections = []
        for box, score, label in zip(boxes, scores, labels):
            if score < self.conf_thresh:
                continue
            if label <= 0 or label >= len(CLASSES):
                continue
            detections.append(Detection(
                box   = tuple(float(v) for v in box),
                label = int(label),
                score = float(score),
            ))
        return detections


# ─── Async Frame Queue ────────────────────────────────────────────────────────
# Running inference in a background thread keeps the display loop at full
# camera frame rate even when GPU inference takes > 33 ms.

class AsyncDetector:
    """
    Wraps PPEDetector in a producer/consumer thread pair.
    Main thread pushes frames; inference thread pushes results.
    """
    def __init__(self, detector: PPEDetector, maxsize: int = 2):
        self.detector    = detector
        self.frame_q     = queue.Queue(maxsize=maxsize)
        self.result_q    = queue.Queue(maxsize=maxsize)
        self._stop_event = threading.Event()
        self._thread     = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def push_frame(self, frame: np.ndarray):
        try:
            self.frame_q.put_nowait(frame)
        except queue.Full:
            pass   # drop frame rather than blocking the display loop

    def get_result(self, timeout: float = 0.0):
        """Returns (detections, statuses, summary) or None."""
        try:
            return self.result_q.get_nowait()
        except queue.Empty:
            return None

    def _run(self):
        while not self._stop_event.is_set():
            try:
                frame = self.frame_q.get(timeout=0.1)
            except queue.Empty:
                continue
            dets      = self.detector.detect(frame)
            statuses  = analyse_frame(dets)
            summary   = build_alert_summary(statuses)
            try:
                self.result_q.put_nowait((dets, statuses, summary))
            except queue.Full:
                pass

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=2)


# ─── Main Real-Time Loop ──────────────────────────────────────────────────────

def run(args):
    # ── Load model ──────────────────────────────────────────────────────────
    detector       = PPEDetector(args.weights, device=args.device,
                                 conf_thresh=args.conf, nms_thresh=args.nms)
    async_detector = AsyncDetector(detector)

    # ── Open video source ────────────────────────────────────────────────────
    source = int(args.source) if args.source.isdigit() else args.source
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        log.error(f"Cannot open video source: {args.source}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  DISPLAY_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
    log.info(f"Video source: {args.source}  "
             f"({int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
             f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")

    # ── State ────────────────────────────────────────────────────────────────
    flash_alert  = FlashingAlert(period=ALERT_FLASH_FRAMES)
    fps_counter  = FPSCounter()
    last_result  = ([], [], {"total_workers": 0, "compliant": 0,
                              "violations": 0, "violation_types": {},
                              "compliance_rate": 1.0})
    frame_idx    = 0
    log.info("Starting detection loop. Press 'q' to quit, 's' to save frame.")

    while True:
        ret, frame = cap.read()
        if not ret:
            log.info("End of stream.")
            break

        frame_idx += 1

        # Push every N-th frame for inference (reduces GPU load)
        if frame_idx % args.skip == 0:
            async_detector.push_frame(frame.copy())

        # Grab latest result (non-blocking)
        result = async_detector.get_result()
        if result is not None:
            last_result = result

        dets, statuses, summary = last_result

        # Flashing alert state
        flash_alert.tick()

        # Annotate frame
        display = frame.copy()
        annotate_frame(display, statuses, dets, summary,
                       fps=fps_counter.fps,
                       flash=flash_alert.is_on)

        fps_counter.tick()

        # ── Display ──────────────────────────────────────────────────────────
        cv2.imshow("PPE Safety Compliance System  (q = quit)", display)

        # ── Optional: log violations to console ─────────────────────────────
        if summary["violations"] > 0 and frame_idx % 30 == 0:
            log.warning(
                f"  [ALERT]  {summary['violations']} violation(s) detected  "
                f"| types: {summary['violation_types']}"
            )

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            # Save annotated screenshot
            save_path = f"runs/detect/frame_{frame_idx:06d}.jpg"
            os.makedirs("runs/detect", exist_ok=True)
            cv2.imwrite(save_path, display)
            log.info(f"  [PHOTO]  Saved screenshot -> {save_path}")

    cap.release()
    async_detector.stop()
    cv2.destroyAllWindows()
    log.info("Detection stopped.")


# ─── FPS Counter ──────────────────────────────────────────────────────────────

class FPSCounter:
    def __init__(self, window: int = 30):
        self._times = []
        self._window = window
        self.fps = 0.0

    def tick(self):
        now = time.perf_counter()
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) > 1:
            self.fps = (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    default_weights = os.path.join(WEIGHTS_DIR, "best.pth")
    parser = argparse.ArgumentParser(description="Real-time PPE detection")
    parser.add_argument("--source",  default=str(VIDEO_SOURCE),
                        help="Video source: 0 (webcam) or path to video file")
    parser.add_argument("--weights", default=default_weights,
                        help="Path to model weights (.pth)")
    parser.add_argument("--conf",    type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--nms",     type=float, default=NMS_IOU_THRESHOLD)
    parser.add_argument("--device",  default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--skip",    type=int, default=1,
                        help="Run inference every N frames (1 = every frame)")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
