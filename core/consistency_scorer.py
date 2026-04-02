"""
consistency_scorer.py
----------------------
DTW-based consistency scoring between two shot sequences.
Supports: single comparison, multi-shot averaging, joint-level analysis.
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass

from core.pose_extractor import ShotSequence


# ── Joint weights ─────────────────────────────────────────────────────────────

JOINT_WEIGHTS: Dict[str, float] = {
    "right_elbow":    0.25,   # most critical for release
    "right_shoulder": 0.20,
    "right_wrist":    0.00,   # no direct wrist angle from MediaPipe
    "right_knee":     0.20,
    "right_hip":      0.15,
    "left_elbow":     0.10,
    "left_shoulder":  0.05,
    "left_knee":      0.05,
}


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class JointScore:
    joint: str
    dtw_distance: float       # raw DTW distance (lower = better)
    score: float              # normalized 0-100 (higher = better)
    weight: float
    is_most_inconsistent: bool = False


@dataclass
class ConsistencyReport:
    overall_score: float
    joint_scores: List[JointScore]
    most_inconsistent_joint: str
    most_inconsistent_phase: str   # "Loading" / "Rising" / "Release" / "Follow-through"
    feedback: List[str]

    @property
    def grade(self) -> str:
        """Convert the overall score into a letter grade: A (≥85), B (≥70), C (≥55), D (<55)."""
        if self.overall_score >= 85:
            return "A"
        elif self.overall_score >= 70:
            return "B"
        elif self.overall_score >= 55:
            return "C"
        else:
            return "D"


# ── DTW core ──────────────────────────────────────────────────────────────────

def _z_normalize(arr: np.ndarray) -> np.ndarray:
    """Z-score normalize a 1-D array: subtract mean and divide by std.
    This removes absolute-level differences caused by camera angle or body
    proportions, so DTW compares the *shape* of the motion curve rather than
    the raw angle values. If the joint barely moves (std ≈ 0), return zeros."""
    std = np.std(arr)
    if std < 1e-6:
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / std


def _dtw_distance(s1: np.ndarray, s2: np.ndarray) -> float:
    """Compute the Dynamic Time Warping distance between two 1-D angle sequences.
    Both sequences are Z-score normalized before comparison so that differences
    in camera angle or body proportions do not inflate the distance — only the
    temporal shape of the motion matters.
    NaN values are interpolated before normalization. Returns a non-negative
    float — lower means the two motion patterns are more similar."""
    s1 = _z_normalize(_fill_nan(s1))
    s2 = _z_normalize(_fill_nan(s2))

    n, m = len(s1), len(s2)
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])

    return float(dtw[n, m])


def _fill_nan(arr: np.ndarray) -> np.ndarray:
    """Replace NaN values in a 1-D array using linear interpolation over valid neighbors.
    If the entire array is NaN (joint never detected), returns an all-zero array instead
    so downstream DTW computation does not crash."""
    arr = arr.copy()
    nan_mask = np.isnan(arr)
    if nan_mask.all():
        return np.zeros_like(arr)
    indices = np.arange(len(arr))
    arr[nan_mask] = np.interp(indices[nan_mask], indices[~nan_mask], arr[~nan_mask])
    return arr


def _normalize_score(dtw_dist: float, scale: float = 10.0) -> float:
    """Convert a Z-normalized DTW distance into a 0–100 consistency score
    using exponential decay: score = 100 * exp(-distance / scale).
    With Z-normalized inputs, typical distances range 0–30, so scale=10 means:
      distance 0  → 100 pts (identical pattern)
      distance 10 → 37 pts  (moderate deviation)
      distance 20 → 14 pts  (large deviation)
    Larger scale = more lenient."""
    return float(100.0 * np.exp(-dtw_dist / scale))


# ── Shot phase detection ──────────────────────────────────────────────────────

def detect_shot_phases(
    seq: ShotSequence,
    segment=None,          # Optional[ShotSegment] — pass the ShotSegment from pose_extractor
) -> Dict[str, Tuple[int, int]]:
    """Divide a shot sequence into four biomechanically-grounded phases.

    If a ShotSegment (from detect_shot_segments / best_shot_segment) is provided,
    uses the real knee-compression and hip-peak landmarks as phase boundaries:

      Loading        [0,               loading_local)   – pre-load, body at rest
      Rising         [loading_local,   rising_local)    – knee bending, coiling
      Release        [rising_local,    release_local)   – extension + ball release
      Follow-through [release_local,   n)               – arm follow, landing

    where *_local = segment boundary frame − segment.start_frame (i.e. local index).

    Falls back to uniform quarter-split when no segment is provided or when any
    boundary is missing (e.g. low-confidence fallback segments).

    Returns a dict mapping phase name → (start_idx, end_idx) into seq.frames.
    """
    n = len(seq.frames)

    # ── Try to use real biomechanical boundaries ──────────────────────────────
    if segment is not None:
        boundaries = segment.phase_boundaries_local()
        l = boundaries.get("loading_frame")
        r = boundaries.get("rising_frame")
        e = boundaries.get("release_frame")

        # All three must be present and in the right order
        if (l is not None and r is not None and e is not None
                and 0 < l < r < e < n):
            return {
                "Loading":        (0,  l),
                "Rising":         (l,  r),
                "Release":        (r,  e),
                "Follow-through": (e,  n),
            }

    # ── Fallback: uniform quarter-split ──────────────────────────────────────
    q = n // 4
    return {
        "Loading":        (0,      q),
        "Rising":         (q,      2 * q),
        "Release":        (2 * q,  3 * q),
        "Follow-through": (3 * q,  n),
    }


def find_most_inconsistent_phase(
    ref: ShotSequence,
    user: ShotSequence,
    joint: str,
    user_segment=None,     # Optional[ShotSegment]
    ref_segment=None,      # Optional[ShotSegment]
) -> str:
    """Identify which shot phase has the largest DTW distance for a specific joint.

    Uses biomechanical phase boundaries from ShotSegment when available.
    The reference sequence is sliced proportionally to match each user phase's
    relative position within the full sequence.
    Returns the phase name (e.g. 'Release') where the joint deviates most.
    """
    phases = detect_shot_phases(user, segment=user_segment)
    worst_phase, worst_dist = "Release", -1.0

    ref_series  = ref.angle_series(joint)
    user_series = user.angle_series(joint)

    for phase_name, (start, end) in phases.items():
        if end <= start:
            continue
        # Map user phase proportionally onto ref sequence
        r_start = int(start / len(user.frames) * len(ref.frames))
        r_end   = int(end   / len(user.frames) * len(ref.frames))
        if r_end <= r_start:
            continue
        dist = _dtw_distance(ref_series[r_start:r_end], user_series[start:end])
        if dist > worst_dist:
            worst_dist  = dist
            worst_phase = phase_name

    return worst_phase


# ── Main class ────────────────────────────────────────────────────────────────

class ConsistencyScorer:
    """
    Usage:
        scorer = ConsistencyScorer()
        report = scorer.compare(ref_seq, user_seq,
                                user_segment=seg, ref_segment=ref_seg)
    """

    def __init__(self, joint_weights: Dict[str, float] = None, dtw_scale: float = 10.0):
        """Set up the scorer with optional custom joint weights and a DTW scale factor.
        joint_weights: maps joint name → importance (must sum to 1.0); defaults to JOINT_WEIGHTS.
        dtw_scale: controls score sensitivity — increase to be more lenient with deviations."""
        self.weights   = joint_weights or JOINT_WEIGHTS
        self.dtw_scale = dtw_scale

    def compare(
        self,
        ref: ShotSequence,
        user: ShotSequence,
        user_segment=None,   # Optional[ShotSegment] — for real phase boundaries
        ref_segment=None,    # Optional[ShotSegment]
    ) -> ConsistencyReport:
        """Compare a reference shot sequence against a user shot sequence and produce a full report.
        Pass user_segment / ref_segment (from best_shot_segment()) to get biomechanically-grounded
        phase boundaries instead of uniform quarter-splits."""
        joint_scores  = []
        active_joints = [j for j, w in self.weights.items() if w > 0]

        for joint in active_joints:
            ref_series  = ref.angle_series(joint)
            user_series = user.angle_series(joint)
            dist  = _dtw_distance(ref_series, user_series)
            score = _normalize_score(dist, self.dtw_scale)
            joint_scores.append(JointScore(
                joint=joint,
                dtw_distance=dist,
                score=score,
                weight=self.weights[joint],
            ))

        total_w = sum(js.weight for js in joint_scores)
        overall = sum(js.score * js.weight for js in joint_scores) / (total_w + 1e-8)

        worst = min(joint_scores, key=lambda js: js.score)
        worst.is_most_inconsistent = True

        worst_phase = find_most_inconsistent_phase(
            ref, user, worst.joint,
            user_segment=user_segment,
            ref_segment=ref_segment,
        )
        feedback    = self._generate_feedback(joint_scores, worst, worst_phase)

        return ConsistencyReport(
            overall_score=round(overall, 1),
            joint_scores=sorted(joint_scores, key=lambda js: js.score),
            most_inconsistent_joint=worst.joint,
            most_inconsistent_phase=worst_phase,
            feedback=feedback,
        )

    def compare_multiple(
        self,
        shots: List[ShotSequence],
    ) -> Tuple[ConsistencyReport, List[ConsistencyReport]]:
        """Measure self-consistency across a series of shots by comparing consecutive pairs.
        Compares shots[0] vs shots[1], shots[1] vs shots[2], etc., producing one report per pair.
        Returns a summary report (average score, most frequently worst joint) alongside the
        full list of per-pair reports. Requires at least 2 shots."""
        if len(shots) < 2:
            raise ValueError("Need at least 2 shots to compare.")

        pair_reports = []
        for i in range(len(shots) - 1):
            pair_reports.append(self.compare(shots[i], shots[i + 1]))

        avg_score = np.mean([r.overall_score for r in pair_reports])
        worst_joint_counts: Dict[str, int] = {}
        for r in pair_reports:
            worst_joint_counts[r.most_inconsistent_joint] = \
                worst_joint_counts.get(r.most_inconsistent_joint, 0) + 1
        most_common_worst = max(worst_joint_counts, key=worst_joint_counts.get)

        summary = ConsistencyReport(
            overall_score=round(float(avg_score), 1),
            joint_scores=pair_reports[0].joint_scores,
            most_inconsistent_joint=most_common_worst,
            most_inconsistent_phase=pair_reports[0].most_inconsistent_phase,
            feedback=[f"Analyzed {len(shots)} shots — average consistency: {avg_score:.1f}"],
        )
        return summary, pair_reports

    # ── Feedback generation ───────────────────────────────────────────────────

    def _generate_feedback(
        self,
        joint_scores: List[JointScore],
        worst: JointScore,
        worst_phase: str,
    ) -> List[str]:
        """Build a list of human-readable feedback strings from the scoring results.
        Generates an overall assessment based on average score, calls out the most
        inconsistent joint and its worst phase, and flags any individual joint that
        scored below 60 as needing focused attention."""
        feedback = []

        JOINT_LABELS = {
            "right_elbow":    "Right Elbow",
            "left_elbow":     "Left Elbow",
            "right_shoulder": "Right Shoulder",
            "left_shoulder":  "Left Shoulder",
            "right_knee":     "Right Knee",
            "left_knee":      "Left Knee",
            "right_hip":      "Right Hip",
            "left_hip":       "Left Hip",
        }

        avg = np.mean([js.score for js in joint_scores])
        if avg >= 85:
            feedback.append("✅ Very consistent form — keep it up!")
        elif avg >= 70:
            feedback.append("👍 Good overall form with minor variation.")
        elif avg >= 55:
            feedback.append("⚠️ Noticeable inconsistency — targeted practice recommended.")
        else:
            feedback.append("❌ Low consistency — focus on fundamentals first.")

        label = JOINT_LABELS.get(worst.joint, worst.joint)
        feedback.append(f"🎯 Most inconsistent joint: **{label}** — biggest deviation during **{worst_phase}**.")

        for js in joint_scores:
            if js.score < 60:
                l = JOINT_LABELS.get(js.joint, js.joint)
                feedback.append(f"📌 {l} scored only {js.score:.0f} — needs focused attention.")

        return feedback