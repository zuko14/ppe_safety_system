"""
detection/safety_logic.py
─────────────────────────────────────────────────────────────────────────────
Pure-Python safety compliance engine.

Given a list of detection results (boxes, labels, scores), this module:
  1. Groups detections by class
  2. For each "person" bounding box, checks whether required PPE (helmet,
     safety vest, goggles) overlaps with that person's box
  3. Returns a list of WorkerStatus objects describing compliance
  4. Generates alert messages for violators

Design principle: this module is intentionally decoupled from OpenCV and
PyTorch so it can be unit-tested in isolation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    CLASSES, CLASS_TO_IDX,
    PPE_OVERLAP_THRESHOLD,
    COLOUR_COMPLIANT, COLOUR_VIOLATION, COLOUR_PERSON,
)


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Detection:
    """A single object detection result."""
    box:   Tuple[float, float, float, float]   # (x1, y1, x2, y2)
    label: int                                  # class index
    score: float                                # confidence score

    @property
    def class_name(self) -> str:
        return CLASSES[self.label] if self.label < len(CLASSES) else "unknown"

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class WorkerStatus:
    """Compliance status for a single detected person."""
    person_box:   Tuple[float, float, float, float]
    has_helmet:   bool = False
    has_vest:     bool = False
    has_goggles:  bool = False
    confidence:   float = 1.0
    # PPE detections associated with this worker
    ppe_detections: List[Detection] = field(default_factory=list)

    @property
    def is_compliant(self) -> bool:
        """Worker is compliant if they have at least a helmet."""
        return self.has_helmet  # extend this rule as needed

    @property
    def violations(self) -> List[str]:
        v = []
        if not self.has_helmet:
            v.append("NO HELMET")
        if not self.has_vest:
            v.append("NO VEST")
        return v

    @property
    def box_colour(self):
        return COLOUR_COMPLIANT if self.is_compliant else COLOUR_VIOLATION

    @property
    def alert_text(self) -> str:
        if self.is_compliant:
            return "✅ COMPLIANT"
        return "⚠️  " + " | ".join(self.violations)


# ─── IoU / Overlap Utilities ──────────────────────────────────────────────────

def _intersection_over_union(a: tuple, b: tuple) -> float:
    """Standard IoU between two (x1,y1,x2,y2) boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union  = area_a + area_b - inter
    return inter / max(union, 1e-6)


def _overlap_fraction(ppe_box: tuple, person_box: tuple) -> float:
    """
    Fraction of ppe_box that lies inside person_box.
    Useful for small PPE items (helmet sits mostly inside person's upper box).
    """
    px1, py1, px2, py2 = ppe_box
    bx1, by1, bx2, by2 = person_box
    ix1, iy1 = max(px1, bx1), max(py1, by1)
    ix2, iy2 = min(px2, bx2), min(py2, by2)
    inter     = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ppe_area  = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    return inter / max(ppe_area, 1e-6)


def _ppe_belongs_to_person(ppe_box: tuple, person_box: tuple,
                            threshold: float = PPE_OVERLAP_THRESHOLD) -> bool:
    """
    Returns True if the PPE item is considered worn by the person.

    Strategy: use the larger of IoU or overlap_fraction.
    Overlap fraction works better for small items like helmets that are
    entirely contained within the person bounding box.
    """
    iou     = _intersection_over_union(ppe_box, person_box)
    overlap = _overlap_fraction(ppe_box, person_box)
    return max(iou, overlap) >= threshold


# ─── Core Safety Check ────────────────────────────────────────────────────────

def analyse_frame(detections: List[Detection]) -> List[WorkerStatus]:
    """
    Main entry point.

    Args:
        detections: list of Detection objects for the current frame

    Returns:
        list of WorkerStatus objects, one per detected person
    """
    # Separate persons from PPE items
    persons = [d for d in detections if d.class_name == "person"]
    helmets  = [d for d in detections if d.class_name == "helmet"]
    vests    = [d for d in detections if d.class_name == "safety_vest"]
    goggles  = [d for d in detections if d.class_name == "goggles"]

    # Also handle explicit violation labels from the dataset
    no_helmets = [d for d in detections if d.class_name == "no_helmet"]
    no_vests   = [d for d in detections if d.class_name == "no_vest"]

    statuses: List[WorkerStatus] = []

    for person in persons:
        status = WorkerStatus(
            person_box  = person.box,
            confidence  = person.score,
        )

        # Check helmet
        for h in helmets:
            if _ppe_belongs_to_person(h.box, person.box):
                status.has_helmet = True
                status.ppe_detections.append(h)

        # If dataset has explicit "no_helmet" label, trust it
        for nh in no_helmets:
            if _ppe_belongs_to_person(nh.box, person.box):
                status.has_helmet = False   # override

        # Check vest
        for v in vests:
            if _ppe_belongs_to_person(v.box, person.box):
                status.has_vest = True
                status.ppe_detections.append(v)
        for nv in no_vests:
            if _ppe_belongs_to_person(nv.box, person.box):
                status.has_vest = False

        # Check goggles
        for g in goggles:
            if _ppe_belongs_to_person(g.box, person.box):
                status.has_goggles = True
                status.ppe_detections.append(g)

        statuses.append(status)

    return statuses


# ─── Alert Summary ────────────────────────────────────────────────────────────

def build_alert_summary(statuses: List[WorkerStatus]) -> dict:
    """
    Return a summary dict useful for logging, dashboards, or external APIs.

    Returns:
        {
          "total_workers": int,
          "compliant":     int,
          "violations":    int,
          "violation_types": {"NO HELMET": int, "NO VEST": int, ...},
          "compliance_rate": float  (0–1)
        }
    """
    from collections import Counter
    violation_counts = Counter()
    n_compliant = 0

    for s in statuses:
        if s.is_compliant:
            n_compliant += 1
        else:
            for v in s.violations:
                violation_counts[v] += 1

    total = len(statuses)
    return {
        "total_workers":    total,
        "compliant":        n_compliant,
        "violations":       total - n_compliant,
        "violation_types":  dict(violation_counts),
        "compliance_rate":  n_compliant / max(total, 1),
    }


# ─── Flashing Alert Helper ────────────────────────────────────────────────────

class FlashingAlert:
    """
    Tracks a 'flash' state so violation boxes pulse red on screen.
    Call .tick() each frame; .is_on returns whether to draw the alert border.
    """
    def __init__(self, period: int = 10):
        self._frame = 0
        self.period = period

    def tick(self):
        self._frame += 1

    @property
    def is_on(self) -> bool:
        return (self._frame // self.period) % 2 == 0


# ─── Unit tests ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Synthetic test
    PERSON_IDX  = CLASS_TO_IDX.get("person",      1)
    HELMET_IDX  = CLASS_TO_IDX.get("helmet",      2)
    VEST_IDX    = CLASS_TO_IDX.get("safety_vest", 3)

    dets = [
        Detection(box=(100, 50, 300, 400),  label=PERSON_IDX, score=0.95),   # worker 1
        Detection(box=(120, 55, 200, 130),  label=HELMET_IDX, score=0.88),   # has helmet
        Detection(box=(105, 200, 295, 380), label=VEST_IDX,   score=0.82),   # has vest
        Detection(box=(400, 50, 600, 400),  label=PERSON_IDX, score=0.91),   # worker 2  (no PPE)
    ]

    results = analyse_frame(dets)
    for r in results:
        print(f"Person box: {r.person_box}  →  {r.alert_text}")

    summary = build_alert_summary(results)
    print("\nSummary:", summary)
