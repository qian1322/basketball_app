"""
pose_extractor.py
-----------------
Extract joint coordinates and joint angles frame-by-frame from video using MediaPipe Pose.
Compatible with MediaPipe new API (0.10+) and legacy API (<0.10).

Also provides automatic shot segmentation via detect_shot_segments(), which finds
shooting motion boundaries from knee-angle compression + hip-rise patterns.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import mediapipe as mp

# ── Version compatibility: unified import ─────────────────────────────────────
# MediaPipe 0.10+ moved solutions to mediapipe.python.solutions
try:
    from mediapipe.python.solutions import pose as mp_pose_module
    from mediapipe.python.solutions import drawing_utils as mp_drawing
except ImportError:
    try:
        from mediapipe.solutions import pose as mp_pose_module          # type: ignore
        from mediapipe.solutions import drawing_utils as mp_drawing     # type: ignore
    except ImportError:
        mp_pose_module = mp.solutions.pose                              # type: ignore
        mp_drawing     = mp.solutions.drawing_utils                     # type: ignore


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class FrameData:
    frame_idx: int
    landmarks: Dict[str, Tuple[float, float, float]]   # name → (x, y, z)
    angles: Dict[str, float]                            # joint_name → degrees
    image: Optional[np.ndarray] = None                 # annotated frame (BGR)


@dataclass
class ShotSequence:
    """Frame sequence of a complete shooting motion."""
    frames: List[FrameData] = field(default_factory=list)
    fps: float = 30.0

    def angle_series(self, joint: str) -> np.ndarray:
        """Return the angle time series for a given joint across all frames as a NumPy array.
        Frames where the joint was not detected are filled with NaN."""
        return np.array([f.angles.get(joint, np.nan) for f in self.frames])

    @property
    def duration_sec(self) -> float:
        """Total duration of the shot sequence in seconds, computed from frame count and FPS."""
        return len(self.frames) / self.fps

    def slice(self, start_pct: float, end_pct: float) -> "ShotSequence":
        """Return a new ShotSequence containing only frames in [start_pct, end_pct] (0–100).
        Used by views to apply manual trim slider values before analysis."""
        n = len(self.frames)
        start_idx = max(0, int(start_pct / 100 * n))
        end_idx   = min(n, int(end_pct   / 100 * n))
        sliced = ShotSequence(fps=self.fps)
        sliced.frames = self.frames[start_idx:end_idx]
        return sliced


# ── Key joint definitions (all integer indices to avoid enum API differences) ─

LM = {
    "nose": 0,
    "left_shoulder": 11,  "right_shoulder": 12,
    "left_elbow":    13,  "right_elbow":    14,
    "left_wrist":    15,  "right_wrist":    16,
    "left_hip":      23,  "right_hip":      24,
    "left_knee":     25,  "right_knee":     26,
    "left_ankle":    27,  "right_ankle":    28,
}

ANGLE_DEFINITIONS: Dict[str, Tuple[int, int, int]] = {
    "right_elbow":    (LM["right_shoulder"], LM["right_elbow"],    LM["right_wrist"]),
    "left_elbow":     (LM["left_shoulder"],  LM["left_elbow"],     LM["left_wrist"]),
    "right_shoulder": (LM["right_elbow"],    LM["right_shoulder"], LM["right_hip"]),
    "left_shoulder":  (LM["left_elbow"],     LM["left_shoulder"],  LM["left_hip"]),
    "right_knee":     (LM["right_hip"],      LM["right_knee"],     LM["right_ankle"]),
    "left_knee":      (LM["left_hip"],       LM["left_knee"],      LM["left_ankle"]),
    "right_hip":      (LM["right_shoulder"], LM["right_hip"],      LM["right_knee"]),
    "left_hip":       (LM["left_shoulder"],  LM["left_hip"],       LM["left_knee"]),
}

LANDMARK_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]


# ── Utility functions ─────────────────────────────────────────────────────────

def _calc_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute the angle at vertex b formed by points a-b-c, returning degrees in range 0-180."""
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))))


def _smooth(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Apply a simple moving-average smoothing to reduce MediaPipe frame-to-frame jitter.
    Uses 'same' mode so the output length matches the input. The window is automatically
    clamped to the array length so very short sequences don't crash."""
    window = min(window, len(arr))
    if window < 2:
        return arr.copy()
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode='same')


# ── Automatic shot segmentation ───────────────────────────────────────────────

@dataclass
class ShotSegment:
    """A detected shooting motion with biomechanically-grounded phase boundaries.

    Frame indices are all relative to the FULL (un-trimmed) ShotSequence passed
    to detect_shot_segments().  After slicing to the trimmed sequence the caller
    must subtract start_frame from every boundary to get local indices.

    Phase boundaries (absolute frame indices, None = not detected):
      loading_frame   – first frame where knee angle drops below baseline (Loading start)
      rising_frame    – frame of maximum knee compression / minimum knee angle (Rising start)
      release_frame   – frame where hip reaches its highest point (Release start)
      (end_frame marks the end of Follow-through)
    """
    start_frame: int
    end_frame: int
    confidence: float              # 0–1
    loading_frame: Optional[int] = None   # Loading → Rising boundary
    rising_frame:  Optional[int] = None   # Rising  → Release boundary
    release_frame: Optional[int] = None   # Release → Follow-through boundary

    def as_pct(self, total_frames: int) -> Tuple[float, float]:
        """Convert start/end to percentage positions (0–100)."""
        return (
            round(self.start_frame / total_frames * 100, 1),
            round(self.end_frame   / total_frames * 100, 1),
        )

    def phase_boundaries_local(self) -> Dict[str, Optional[int]]:
        """Return phase boundary frame indices relative to start_frame (i.e. within
        the trimmed ShotSequence).  Use these directly as slice indices into seq.frames."""
        def _local(f):
            return None if f is None else max(0, f - self.start_frame)
        return {
            "loading_frame":  _local(self.loading_frame),
            "rising_frame":   _local(self.rising_frame),
            "release_frame":  _local(self.release_frame),
        }


def detect_shot_segments(
    seq: ShotSequence,
    min_knee_drop_deg: float = 15.0,
    min_hip_rise_norm: float = 0.04,
    min_segment_frames: int = 15,
    max_segment_frames: int = 180,
    merge_gap_frames: int = 10,
) -> List[ShotSegment]:
    """
    Automatically detect shooting motion segments within a full ShotSequence.

    Algorithm overview
    ------------------
    A basketball shot has a consistent biomechanical signature:

      1. LOAD  — knees bend (knee angle drops below resting baseline)
      2. RISE  — hips and shoulders accelerate upward (hip y-coordinate drops,
                 since MediaPipe y=0 is top of frame)
      3. RELEASE — wrist/elbow reach peak height; knees re-extend

    We detect this pattern using two signals derived from the MediaPipe landmarks:

      knee_signal  = average of right_knee and left_knee angles, smoothed.
                     A drop of ≥ min_knee_drop_deg below the local baseline
                     marks the start of a loading phase.

      hip_signal   = average normalized y-coordinate of both hips, smoothed.
                     A rise (y decrease in image coords) of ≥ min_hip_rise_norm
                     confirms the upward jump/extension phase.

    Detection steps
    ---------------
    1. Extract and smooth both signals across the entire sequence.
    2. Find frames where knee_signal is below (baseline − threshold):
       these are candidate "loading" frames.
    3. For each contiguous run of loading frames, look ahead up to
       max_segment_frames for a corresponding hip rise.
    4. If found, the segment runs from (first loading frame − small pre-roll)
       to (hip-peak frame + small follow-through tail).
    5. Nearby segments are merged if the gap between them is ≤ merge_gap_frames.
    6. Segments shorter than min_segment_frames or longer than max_segment_frames
       are discarded.

    Parameters
    ----------
    seq                 : Full ShotSequence (may contain non-shooting frames)
    min_knee_drop_deg   : How many degrees the knee must bend below baseline
                          to count as a loading phase (default 15°).
    min_hip_rise_norm   : Minimum hip y-coordinate rise (in normalized 0–1 units)
                          required to confirm an upward jump/extension (default 0.04,
                          roughly 3–5% of frame height).
    min_segment_frames  : Discard segments shorter than this (default 15 ≈ 0.5s@30fps).
    max_segment_frames  : Discard segments longer than this (default 180 = 6s@30fps).
    merge_gap_frames    : Merge two adjacent segments if the gap is ≤ this (default 10).

    Returns
    -------
    List of ShotSegment, sorted by start_frame. Empty list if nothing detected.
    Falls back gracefully: if signals are too noisy or too short, returns the
    entire sequence as a single low-confidence segment rather than crashing.
    """
    n = len(seq.frames)
    if n < min_segment_frames:
        # Sequence too short to analyse — return it whole with low confidence
        return [ShotSegment(start_frame=0, end_frame=n - 1, confidence=0.3)]

    # ── Build raw signal arrays ───────────────────────────────────────────────
    knee_angles = np.full(n, np.nan)
    hip_y       = np.full(n, np.nan)

    for i, frame in enumerate(seq.frames):
        rk = frame.angles.get("right_knee", np.nan)
        lk = frame.angles.get("left_knee",  np.nan)
        if not (np.isnan(rk) and np.isnan(lk)):
            knee_angles[i] = np.nanmean([rk, lk])

        rh = frame.landmarks.get("right_hip")
        lh = frame.landmarks.get("left_hip")
        ys = []
        if rh: ys.append(rh[1])   # MediaPipe y: 0=top, 1=bottom
        if lh: ys.append(lh[1])
        if ys:
            hip_y[i] = float(np.mean(ys))

    # Fill NaN via linear interpolation
    def _fill(arr):
        mask = np.isnan(arr)
        if mask.all():
            return arr
        idx = np.arange(len(arr))
        arr[mask] = np.interp(idx[mask], idx[~mask], arr[~mask])
        return arr

    knee_angles = _fill(knee_angles)
    hip_y       = _fill(hip_y)

    # Smooth to reduce jitter (5-frame window ≈ 0.17s @30fps)
    knee_smooth = _smooth(knee_angles, window=5)
    hip_smooth  = _smooth(hip_y,       window=5)

    # ── Step 1: find loading frames (knee compression) ────────────────────────
    # Baseline: rolling median over a 2-second window to handle camera movement
    baseline_window = min(60, n // 2)
    knee_baseline = np.array([
        np.median(knee_smooth[max(0, i - baseline_window):i + baseline_window])
        for i in range(n)
    ])
    knee_drop = knee_baseline - knee_smooth   # positive = bent below baseline

    loading_mask = knee_drop >= min_knee_drop_deg   # True where knees are loaded

    # ── Step 2: find contiguous loading runs ──────────────────────────────────
    loading_runs: List[Tuple[int, int]] = []
    in_run = False
    run_start = 0
    for i in range(n):
        if loading_mask[i] and not in_run:
            in_run = True
            run_start = i
        elif not loading_mask[i] and in_run:
            in_run = False
            loading_runs.append((run_start, i - 1))
    if in_run:
        loading_runs.append((run_start, n - 1))

    # ── Step 3: confirm each run with a hip rise ──────────────────────────────
    raw_segments: List[ShotSegment] = []

    for run_start, run_end in loading_runs:
        # Look ahead up to max_segment_frames for hip rise
        look_end   = min(n - 1, run_end + max_segment_frames)
        hip_window = hip_smooth[run_start:look_end + 1]

        # Hip rises = y decreases (top of frame = 0)
        hip_at_load = hip_smooth[run_start]
        hip_min_idx = int(np.argmin(hip_window))   # lowest y = highest body position
        hip_rise    = hip_at_load - hip_window[hip_min_idx]   # positive = rose

        if hip_rise < min_hip_rise_norm:
            confidence = 0.4
        else:
            knee_clarity = min(1.0, float(np.max(knee_drop[run_start:run_end + 1])) / 40.0)
            hip_clarity  = min(1.0, float(hip_rise) / 0.12)
            confidence   = round((knee_clarity + hip_clarity) / 2, 2)

        # Segment boundaries
        pre_roll       = max(0, run_start - 5)
        release_abs    = run_start + hip_min_idx          # hip peak = Release start
        follow_through = min(n - 1, release_abs + 15)    # 15 frames of follow-through

        seg_len = follow_through - pre_roll + 1
        if seg_len < min_segment_frames or seg_len > max_segment_frames:
            continue

        # ── Biomechanical phase boundaries ────────────────────────────────────
        # Loading start  = pre_roll (already a few frames before knee drop)
        # Rising start   = frame of maximum knee compression within the loading run
        knee_run_slice  = knee_smooth[run_start:run_end + 1]
        max_compression = run_start + int(np.argmin(knee_run_slice))  # most bent frame

        raw_segments.append(ShotSegment(
            start_frame=pre_roll,
            end_frame=follow_through,
            confidence=confidence,
            loading_frame=run_start,        # knee starts dropping  → Loading begins
            rising_frame=max_compression,   # knee most bent        → Rising begins
            release_frame=release_abs,      # hip at peak height    → Release begins
        ))

    # ── Step 4: merge nearby segments ─────────────────────────────────────────
    if not raw_segments:
        return [ShotSegment(start_frame=0, end_frame=n - 1, confidence=0.2)]

    raw_segments.sort(key=lambda s: s.start_frame)
    merged: List[ShotSegment] = [raw_segments[0]]
    for seg in raw_segments[1:]:
        prev = merged[-1]
        if seg.start_frame - prev.end_frame <= merge_gap_frames:
            # Keep phase boundaries from whichever half has higher confidence
            best = seg if seg.confidence > prev.confidence else prev
            merged[-1] = ShotSegment(
                start_frame=prev.start_frame,
                end_frame=seg.end_frame,
                confidence=max(prev.confidence, seg.confidence),
                loading_frame=best.loading_frame,
                rising_frame=best.rising_frame,
                release_frame=best.release_frame,
            )
        else:
            merged.append(seg)

    return merged


def best_shot_segment(seq: ShotSequence, **kwargs) -> ShotSegment:
    """Return the single highest-confidence detected shot segment.
    Useful when the video is expected to contain exactly one shot.
    kwargs are forwarded to detect_shot_segments()."""
    segments = detect_shot_segments(seq, **kwargs)
    return max(segments, key=lambda s: s.confidence)


# ── Main class ────────────────────────────────────────────────────────────────

class PoseExtractor:
    """
    Usage:
        extractor = PoseExtractor()
        sequence  = extractor.process_video("shot.mp4", annotate=True)

        # Auto-detect the shooting motion:
        seg = best_shot_segment(sequence)
        start_pct, end_pct = seg.as_pct(len(sequence.frames))
        clean_seq = sequence.slice(start_pct, end_pct)

        # Or let the user override with manual trim sliders:
        clean_seq = sequence.slice(user_start_pct, user_end_pct)
    """

    def __init__(self, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        """Initialize the extractor with MediaPipe confidence thresholds.
        Lower thresholds increase recall but may introduce noisy detections."""
        self._det_conf = min_detection_confidence
        self._trk_conf = min_tracking_confidence

    def _make_pose(self):
        """Instantiate a MediaPipe Pose context manager using the stored confidence settings."""
        return mp_pose_module.Pose(
            min_detection_confidence=self._det_conf,
            min_tracking_confidence=self._trk_conf,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def process_video(
        self,
        video_path: str,
        annotate: bool = True,
        max_frames: int = 300,
        start_pct: float = 0.0,
        end_pct: float = 100.0,
    ) -> ShotSequence:
        """Extract pose data from a video file.

        If start_pct / end_pct are provided (0–100), only frames within that
        percentage range are processed — this is the fast path when the caller
        already knows the trim bounds (e.g. from manual sliders or a previous
        auto-detect call).  Default (0, 100) processes the entire file.

        For auto-detection, call process_video() with defaults first, then use
        detect_shot_segments() / best_shot_segment() on the result, and finally
        call sequence.slice() or re-call process_video() with the refined bounds.
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames

        # Compute absolute frame range from percentages
        frame_start = max(0, int(start_pct / 100 * total_frames))
        frame_end   = min(total_frames, int(end_pct / 100 * total_frames))

        sequence = ShotSequence(fps=fps)

        with self._make_pose() as pose:
            idx = 0
            read_idx = 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)

            while cap.isOpened() and read_idx < (frame_end - frame_start) and idx < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_data = self._process_frame(frame, pose, frame_start + read_idx, annotate)
                if frame_data is not None:
                    sequence.frames.append(frame_data)
                read_idx += 1
                idx += 1

        cap.release()
        return sequence

    def process_video_auto(
        self,
        video_path: str,
        annotate: bool = True,
        max_frames: int = 300,
    ) -> Tuple[ShotSequence, ShotSegment]:
        """Process the full video, auto-detect the best shot segment, and return
        both the trimmed ShotSequence and the ShotSegment metadata.

        This is the recommended entry point for the training sample upload flow
        (where users don't interact with trim sliders). The compare flow should
        still use process_video() + manual sliders for maximum user control.

        Returns
        -------
        (trimmed_sequence, segment)
            trimmed_sequence : ShotSequence containing only the detected shot frames
            segment          : ShotSegment with start/end frame indices and confidence
        """
        full_seq = self.process_video(video_path, annotate=annotate, max_frames=max_frames)
        segment  = best_shot_segment(full_seq)
        start_pct, end_pct = segment.as_pct(len(full_seq.frames))
        trimmed = full_seq.slice(start_pct, end_pct)
        return trimmed, segment

    # ── Internal methods ──────────────────────────────────────────────────────

    def _process_frame(self, frame, pose, idx, annotate) -> Optional[FrameData]:
        """Run MediaPipe on a single BGR frame, compute joint angles, and optionally draw landmarks.
        Returns None if no pose is detected in the frame."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        if not result.pose_landmarks:
            return None

        lms = result.pose_landmarks.landmark

        # Joint coordinates
        landmarks = {
            LANDMARK_NAMES[i]: (lm.x, lm.y, lm.z)
            for i, lm in enumerate(lms)
            if i < len(LANDMARK_NAMES)
        }

        # Joint angles (integer indices, compatible with all versions)
        angles = {}
        for joint_name, (ai, bi, ci) in ANGLE_DEFINITIONS.items():
            try:
                a = np.array([lms[ai].x, lms[ai].y, lms[ai].z])
                b = np.array([lms[bi].x, lms[bi].y, lms[bi].z])
                c = np.array([lms[ci].x, lms[ci].y, lms[ci].z])
                angles[joint_name] = _calc_angle(a, b, c)
            except (IndexError, AttributeError):
                angles[joint_name] = float("nan")

        # Visualization annotation
        annotated = None
        if annotate:
            annotated = frame.copy()
            try:
                mp_drawing.draw_landmarks(
                    annotated,
                    result.pose_landmarks,
                    mp_pose_module.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(255, 255, 0), thickness=2),
                )
            except Exception:
                pass  # annotation failure does not affect data extraction

        return FrameData(frame_idx=idx, landmarks=landmarks, angles=angles, image=annotated)