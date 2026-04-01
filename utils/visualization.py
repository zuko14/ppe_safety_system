"""
utils/visualization.py
─────────────────────────────────────────────────────────────────────────────
All OpenCV drawing helpers for the real-time PPE detection pipeline.
"""

import cv2
import numpy as np
from typing import List, Tuple

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    CLASSES,
    COLOUR_COMPLIANT, COLOUR_VIOLATION, COLOUR_PERSON,
    COLOUR_HELMET, COLOUR_VEST, COLOUR_TEXT_BG,
    FONT_SCALE, FONT_THICKNESS,
)
from detection.safety_logic import WorkerStatus, Detection


# ─── Per-class colours (BGR) ──────────────────────────────────────────────────
CLASS_COLOURS = {
    "person":      COLOUR_PERSON,
    "helmet":      COLOUR_HELMET,
    "safety_vest": COLOUR_VEST,
    "goggles":     (180, 255, 180),
    "no_helmet":   COLOUR_VIOLATION,
    "no_vest":     COLOUR_VIOLATION,
}


# ─── Label with Background ────────────────────────────────────────────────────

def draw_label(frame: np.ndarray, text: str, pos: Tuple[int, int],
               colour=(255, 255, 255), bg_colour=COLOUR_TEXT_BG,
               font_scale: float = FONT_SCALE,
               thickness: int = FONT_THICKNESS) -> None:
    """Draw a text label with a filled background rectangle."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    # Background rectangle
    cv2.rectangle(frame,
                  (x, y - th - baseline - 2),
                  (x + tw + 4, y + baseline - 2),
                  bg_colour, -1)
    cv2.putText(frame, text, (x + 2, y - 2),
                font, font_scale, colour, thickness, cv2.LINE_AA)


# ─── Worker Bounding Box ──────────────────────────────────────────────────────

def draw_worker(frame: np.ndarray, status: WorkerStatus,
                flash: bool = False) -> None:
    """
    Draw the person bounding box and compliance label.
      • Compliant  → solid green box
      • Violation  → thick red box (flashing when flash=True)
    """
    x1, y1, x2, y2 = [int(v) for v in status.person_box]
    colour    = status.box_colour
    thickness = 3

    if not status.is_compliant:
        if flash:
            # Draw an extra thick outer glow for the alert
            cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3),
                          COLOUR_VIOLATION, 5)
        # Fill top strip with semi-transparent red
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y1 + 28), COLOUR_VIOLATION, -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    # Main bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, thickness)

    # Label text
    label_text = f"{status.alert_text}  ({status.confidence:.2f})"
    draw_label(frame, label_text, (x1, y1),
               colour=colour, bg_colour=COLOUR_TEXT_BG)


# ─── PPE Item Boxes ───────────────────────────────────────────────────────────

def draw_ppe_detections(frame: np.ndarray,
                        detections: List[Detection]) -> None:
    """Draw small bounding boxes for all PPE items."""
    for det in detections:
        cls  = det.class_name
        col  = CLASS_COLOURS.get(cls, (200, 200, 200))
        x1, y1, x2, y2 = [int(v) for v in det.box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        draw_label(frame, f"{cls} {det.score:.2f}",
                   (x1, y2 + 14), colour=col,
                   font_scale=FONT_SCALE * 0.85)


# ─── HUD Overlay ─────────────────────────────────────────────────────────────

def draw_hud(frame: np.ndarray, summary: dict, fps: float) -> None:
    """
    Draw a Heads-Up Display in the top-right corner showing:
      • FPS
      • Total workers detected
      • Compliant / violation count
      • Compliance rate
    """
    h, w = frame.shape[:2]
    panel_w, panel_h = 260, 130
    px1, py1 = w - panel_w - 10, 10
    px2, py2 = w - 10, 10 + panel_h

    # Semi-transparent dark panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (px1, py1), (px2, py2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.rectangle(frame, (px1, py1), (px2, py2), (80, 80, 80), 1)

    lines = [
        (f"FPS:  {fps:5.1f}",               (200, 200, 200)),
        (f"Workers:  {summary['total_workers']}",              (220, 220, 220)),
        (f"Compliant: {summary['compliant']}",                (0,   200,  0)),
        (f"Violations: {summary['violations']}",              (0,   80,  255)),
        (f"Rate: {summary['compliance_rate'] * 100:.0f}%",    (200, 200, 200)),
    ]
    for i, (text, colour) in enumerate(lines):
        y = py1 + 22 + i * 22
        cv2.putText(frame, text, (px1 + 10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, colour, 1, cv2.LINE_AA)


# ─── Full-Screen Alert Banner ─────────────────────────────────────────────────

def draw_alert_banner(frame: np.ndarray, message: str,
                      flash: bool = True) -> None:
    """
    Red banner at the bottom of the frame for critical alerts.
    Only shown when flash=True.
    """
    if not flash:
        return
    h, w = frame.shape[:2]
    bh = 50
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bh), (w, h), COLOUR_VIOLATION, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, f"  ⚠  SAFETY ALERT: {message}",
                (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                (255, 255, 255), 2, cv2.LINE_AA)


# ─── Frame Annotation (all-in-one) ───────────────────────────────────────────

def annotate_frame(frame: np.ndarray,
                   statuses: List[WorkerStatus],
                   all_detections: List[Detection],
                   summary: dict,
                   fps: float,
                   flash: bool = False) -> np.ndarray:
    """
    Apply all overlays to a frame and return it.

    Args:
        frame          : BGR frame from OpenCV
        statuses       : list of WorkerStatus from safety_logic.analyse_frame()
        all_detections : full list of Detection objects (for PPE boxes)
        summary        : dict from safety_logic.build_alert_summary()
        fps            : current frames-per-second
        flash          : whether this is a "flash on" frame for alerts

    Returns:
        annotated frame (in-place modification + return)
    """
    # Draw all PPE detection boxes (lightweight, drawn first so boxes overlay)
    non_person = [d for d in all_detections if d.class_name != "person"]
    draw_ppe_detections(frame, non_person)

    # Draw worker boxes with compliance status
    for status in statuses:
        draw_worker(frame, status, flash=flash)

    # HUD
    draw_hud(frame, summary, fps)

    # Banner if any violations
    if summary["violations"] > 0:
        viol_types = ", ".join(summary["violation_types"].keys())
        draw_alert_banner(frame, viol_types, flash=flash)

    return frame
