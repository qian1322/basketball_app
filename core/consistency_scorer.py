"""
consistency_scorer.py
----------------------
Compute consistency scores between two shooting motions using DTW (Dynamic Time Warping).
Supports: single comparison, multi-shot averaging, and per-joint granular analysis.
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass

from core.pose_extractor import ShotSequence

def normalize(series):
    series = np.array(series)
    return (series - np.mean(series)) / (np.std(series) + 1e-6)
# ── Config: Joint Weights ──────────────────────────────────────────────────────

JOINT_WEIGHTS: Dict[str, float] = {
    "right_elbow":    0.25,   # Shooting elbow is most critical
    "right_shoulder": 0.20,
    "right_wrist":    0.00,   # MediaPipe doesn't directly give wrist angle; set to 0
    "right_knee":     0.20,
    "right_hip":      0.15,
    "left_elbow":     0.10,
    "left_shoulder":  0.05,
    "left_knee":      0.05,
}


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class JointScore:
    joint: str
    dtw_distance: float       # Raw DTW distance (lower is better)
    score: float              # Normalized 0-100 (higher is better)
    weight: float
    is_most_inconsistent: bool = False


@dataclass
class ConsistencyReport:
    overall_score: float                  # 0-100
    joint_scores: List[JointScore]
    most_inconsistent_joint: str
    most_inconsistent_phase: str          # "Loading" / "Rising" / "Release" / "Follow-through"
    feedback: List[str]                   # Natural language feedback list

    @property
    def grade(self) -> str:
        if self.overall_score >= 85:
            return "A"
        elif self.overall_score >= 70:
            return "B"
        elif self.overall_score >= 55:
            return "C"
        else:
            return "D"


# ── DTW Core ───────────────────────────────────────────────────────────────

def _dtw_distance(s1: np.ndarray, s2: np.ndarray) -> float:
    """Standard DTW distance with NaN handling."""
    # Replace NaN with linear interpolation
    s1 = _fill_nan(s1)
    s2 = _fill_nan(s2)

    n, m = len(s1), len(s2)
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])

    return float(dtw[n, m])


def _fill_nan(arr: np.ndarray) -> np.ndarray:
    arr = arr.copy()
    nan_mask = np.isnan(arr)
    if nan_mask.all():
        return np.zeros_like(arr)
    indices = np.arange(len(arr))
    arr[nan_mask] = np.interp(indices[nan_mask], indices[~nan_mask], arr[~nan_mask])
    return arr


def _normalize_score(dtw_dist: float, scale: float = 200.0) -> float:
    """Convert DTW distance to a 0-100 score (exponential decay)."""
    return float(100.0 * np.exp(-dtw_dist / scale))


# ── Shot Phase Detection ────────────────────────────────────────────────────

def detect_shot_phases(seq: ShotSequence) -> Dict[str, Tuple[int, int]]:
    """
    Detect shot phases using biomechanical signals.

    Loading        → knee angle minimum
    Rising         → knee extension
    Release        → elbow angle maximum
    Follow-through → after release
    """

    knee = np.array(seq.angle_series("right_knee"))
    elbow = np.array(seq.angle_series("right_elbow"))

    n = len(seq.frames)

    # ── Smooth signals (reduce MediaPipe noise) ──
    def smooth(x, k=5):
        return np.convolve(x, np.ones(k)/k, mode="same")

    knee = smooth(knee)
    elbow = smooth(elbow)

    # ── 1. Knee minimum (loading end) ──
    knee_idx = int(np.argmin(knee))

    # 限制 knee 不要太靠后
    knee_idx = min(knee_idx, int(n * 0.6))

    # ── 2. Elbow maximum (release) ──
    # release 应该发生在 knee 之后
    elbow_search = elbow[knee_idx:]
    release_idx = knee_idx + int(np.argmax(elbow_search))

    # 限制 release 不要太靠后
    release_idx = min(release_idx, int(n * 0.9))

    # ── 3. Rising midpoint ──
    rising_idx = (knee_idx + release_idx) // 2

    # 防止 phase 太短
    if knee_idx < 5:
        knee_idx = 5

    if release_idx - knee_idx < 5:
        release_idx = knee_idx + 5

    return {
        "Loading": (0, knee_idx),
        "Rising": (knee_idx, rising_idx),
        "Release": (rising_idx, release_idx),
        "Follow-through": (release_idx, n),
    }


def find_most_inconsistent_phase(
    ref: ShotSequence,
    user: ShotSequence,
    joint: str,
) -> str:
    """Find the most inconsistent phase."""
    phases = detect_shot_phases(user)
    worst_phase, worst_dist = "Release", -1.0

    ref_series = ref.angle_series(joint)
    user_series = user.angle_series(joint)

    for phase_name, (start, end) in phases.items():
        # Scale ref proportionally
        r_start = int(start / len(user.frames) * len(ref.frames))
        r_end = int(end / len(user.frames) * len(ref.frames))
        dist = _dtw_distance(ref_series[r_start:r_end], user_series[start:end])
        if dist > worst_dist:
            worst_dist = dist
            worst_phase = phase_name

            worst_dist = dist
    return worst_phase


# ── Main Class ────────────────────────────────────────────────────────────────

class ConsistencyScorer:
    """
    Usage:
        scorer = ConsistencyScorer()
        report = scorer.compare(reference_sequence, user_sequence)
    """

    def __init__(self, joint_weights: Dict[str, float] = None, dtw_scale: float = 200.0):
        self.weights = joint_weights or JOINT_WEIGHTS
        self.dtw_scale = dtw_scale

    def compare(self, ref: ShotSequence, user: ShotSequence) -> ConsistencyReport:
        """
        Compare reference and user motions, generate a full report.
        """
        joint_scores = []
        active_joints = [j for j, w in self.weights.items() if w > 0]

        for joint in active_joints:
            ref_series = normalize(ref.angle_series(joint))
            user_series = normalize(user.angle_series(joint))
            dist = _dtw_distance(ref_series, user_series)
            score = _normalize_score(dist, self.dtw_scale)
            joint_scores.append(JointScore(
                joint=joint,
                dtw_distance=dist,
                score=score,
                weight=self.weights[joint],
            ))

        # Weighted overall score
        total_w = sum(js.weight for js in joint_scores)
        overall = sum(js.score * js.weight for js in joint_scores) / (total_w + 1e-8)

        # Worst joint
        worst = min(joint_scores, key=lambda js: js.score)
        worst.is_most_inconsistent = True

        # Worst phase
        worst_phase = find_most_inconsistent_phase(ref, user, worst.joint)

        # Generate feedback
        feedback = self._generate_feedback(joint_scores, worst, worst_phase)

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
        """
        Compare multiple shots against each other, return a summary and per-pair reports.
        Advanced feature: analyze a player's own motion stability.
        """
        if len(shots) < 2:
            raise ValueError("At least 2 shots are required for comparison")

        pair_reports = []
        for i in range(len(shots) - 1):
            report = self.compare(shots[i], shots[i + 1])
            pair_reports.append(report)

        # Use average score as summary report (simplified)
        avg_score = np.mean([r.overall_score for r in pair_reports])
        worst_joint_counts: Dict[str, int] = {}
        for r in pair_reports:
            worst_joint_counts[r.most_inconsistent_joint] = \
                worst_joint_counts.get(r.most_inconsistent_joint, 0) + 1
        most_common_worst = max(worst_joint_counts, key=worst_joint_counts.get)

        summary = ConsistencyReport(
            overall_score=round(float(avg_score), 1),
            joint_scores=pair_reports[0].joint_scores,   # Use first pair's joint scores
            most_inconsistent_joint=most_common_worst,
            most_inconsistent_phase=pair_reports[0].most_inconsistent_phase,
            feedback=[f"Combined analysis of {len(shots)} shots: average consistency {avg_score:.1f}"],
        )
        return summary, pair_reports

    # ── Feedback Text Generation ───────────────────────────────────────────────

    def _generate_feedback(
        self,
        joint_scores: List[JointScore],
        worst: JointScore,
        worst_phase: str,
    ) -> List[str]:
        feedback = []
        joint_en = {
            "right_elbow": "Right Elbow",
            "left_elbow": "Left Elbow",
            "right_shoulder": "Right Shoulder",
            "left_shoulder": "Left Shoulder",
            "right_knee": "Right Knee",
            "left_knee": "Left Knee",
            "right_hip": "Right Hip",
            "left_hip": "Left Hip",
        }

        # Overall assessment
        avg = np.mean([js.score for js in joint_scores])
        if avg >= 85:
            feedback.append("✅ Overall motion is very consistent. Keep it up!")
        elif avg >= 70:
            feedback.append("👍 Overall motion is good with minor room for improvement.")
        elif avg >= 55:
            feedback.append("⚠️ Motion shows some variation. Targeted practice is recommended.")
        else:
            feedback.append("❌ Motion consistency is low. Focus on fundamentals.")

        # Worst joint
        en_name = joint_en.get(worst.joint, worst.joint)
        feedback.append(f"🎯 Most unstable joint: {en_name} — largest deviation in the '{worst_phase}' phase.")

        # Per-joint suggestions
        for js in joint_scores:
            if js.score < 60:
                en = joint_en.get(js.joint, js.joint)
                feedback.append(f"📌 {en} consistency is only {js.score:.0f}. Needs attention.")

        return feedback
