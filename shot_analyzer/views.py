import base64
import json
import math
import os
import sys
import tempfile

import cv2

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.consistency_scorer import JOINT_WEIGHTS, ConsistencyScorer
from core.pose_extractor import PoseExtractor, ShotSequence
from core.shot_detector import ShotDetector
from core.shot_featurizer import featurize
from core.shot_trainer import ShotModelFitter
from utils.visualizer import (
    JOINT_LABELS,
    fig_to_bytes,
    plot_angle_curves,
    plot_joint_bars,
    plot_radar,
    plot_score_card,
)

from .forms import ScoreShotForm, TrainingSampleForm
from .models import AnalysisSession, PersonalModel, PlayerTemplate, TrainingSample
from .services import serialize_sequence, start_training_thread


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fig_to_base64(fig) -> str:
    """Convert a matplotlib Figure to a base64 PNG string, then close the figure."""
    png_bytes = fig_to_bytes(fig)
    plt.close(fig)
    return base64.b64encode(png_bytes).decode('utf-8')


def _save_temp_video(uploaded_file) -> str:
    """Save an uploaded file to a temp path and return that path."""
    suffix = os.path.splitext(uploaded_file.name)[-1] or '.mp4'
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    for chunk in uploaded_file.chunks():
        tmp.write(chunk)
    tmp.flush()
    tmp.close()
    return tmp.name


def _trim_sequence(seq: ShotSequence, start_pct: float, end_pct: float) -> ShotSequence:
    """Return a sub-sequence based on percentage start/end of total frames."""
    n = len(seq.frames)
    start_idx = int(start_pct / 100.0 * n)
    end_idx = max(start_idx + 1, int(end_pct / 100.0 * n))
    trimmed = ShotSequence(fps=seq.fps)
    trimmed.frames = seq.frames[start_idx:end_idx]
    return trimmed


def _get_or_create_personal_model(user) -> PersonalModel:
    model_obj, _ = PersonalModel.objects.get_or_create(user=user)
    return model_obj


def _deserialize_template_sequence(sequence_json: str) -> ShotSequence:
    """Reconstruct a ShotSequence from a PlayerTemplate's stored JSON."""
    from core.pose_extractor import FrameData
    data = json.loads(sequence_json)
    seq = ShotSequence(fps=data['fps'])
    for f in data['frames']:
        seq.frames.append(FrameData(
            frame_idx=f['frame_idx'],
            landmarks={},
            angles=f['angles'],
            image=None,
        ))
    return seq


# ── Auth ──────────────────────────────────────────────────────────────────────

def register_view(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('home')
    else:
        form = UserCreationForm()
    return render(request, 'shot_analyzer/register.html', {'form': form})


def login_view(request):
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            login(request, form.get_user())
            return redirect(request.GET.get('next', 'home'))
    else:
        form = AuthenticationForm()
    return render(request, 'shot_analyzer/login.html', {'form': form})


def logout_view(request):
    logout(request)
    return redirect('login')


# ── Home ──────────────────────────────────────────────────────────────────────

@login_required
def home(request):
    recent_sessions = AnalysisSession.objects.filter(user=request.user)[:5]
    personal_model = _get_or_create_personal_model(request.user)
    sample_counts = {
        'total':  TrainingSample.objects.filter(user=request.user).count(),
        'made':   TrainingSample.objects.filter(user=request.user, label=1).count(),
        'missed': TrainingSample.objects.filter(user=request.user, label=0).count(),
    }
    return render(request, 'shot_analyzer/home.html', {
        'recent_sessions': recent_sessions,
        'personal_model': personal_model,
        'sample_counts': sample_counts,
    })


# ── Compare — step 1: extract preview frames ─────────────────────────────────

@login_required
def extract_preview_frames(request):
    """AJAX endpoint: save uploaded video(s) to session temp files and return
    evenly-spaced thumbnail frames for the trim preview.
    When a player template is selected, only the user video is required."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    using_template = bool(request.POST.get('template_id'))

    if 'user_video' not in request.FILES:
        return JsonResponse({'error': 'Your shot video is required.'}, status=400)
    if not using_template and 'ref_video' not in request.FILES:
        return JsonResponse({'error': 'Reference video is required.'}, status=400)

    def _extract_thumbnails(video_path: str, n: int = 21):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        thumbnails = []
        for i in range(n):
            frame_idx = int(i / (n - 1) * (total_frames - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                h, w = frame.shape[:2]
                thumb = cv2.resize(frame, (320, int(h * 320 / w)))
                _, buf = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
                thumbnails.append(base64.b64encode(buf.tobytes()).decode('utf-8'))
            else:
                thumbnails.append(None)
        cap.release()
        return thumbnails, total_frames

    # Clean up old temp files
    for key in ('ref_video_path', 'user_video_path'):
        old_path = request.session.get(key)
        if old_path and os.path.exists(old_path):
            try:
                os.unlink(old_path)
            except Exception:
                pass

    def _detect_and_cache(video_path: str, session_key: str):
        """Run ShotDetector on a video, cache the full sequence in session,
        and return the detected first shot's start/end as percentages (0-100)."""
        detector = ShotDetector()
        full_seq, segments = detector.detect_from_video(video_path)
        request.session[session_key] = serialize_sequence(full_seq)
        if segments:
            n = len(full_seq.frames)
            start_pct = round(segments[0].start_frame / n * 100, 1)
            end_pct   = round(segments[0].end_frame   / n * 100, 1)
            return start_pct, end_pct
        return 0.0, 100.0

    try:
        user_path = _save_temp_video(request.FILES['user_video'])
        request.session['user_video_path'] = user_path
        request.session['user_video_name'] = request.FILES['user_video'].name

        user_thumbs, user_total = _extract_thumbnails(user_path)
        user_start_pct, user_end_pct = _detect_and_cache(user_path, 'user_sequence_json')

        response_data = {
            'user_frames':     user_thumbs,
            'user_total':      user_total,
            'user_start_pct':  user_start_pct,
            'user_end_pct':    user_end_pct,
        }

        if using_template:
            request.session['template_id'] = request.POST['template_id']
            request.session.pop('ref_video_path', None)
            request.session.pop('ref_sequence_json', None)
        else:
            ref_path = _save_temp_video(request.FILES['ref_video'])
            request.session['ref_video_path'] = ref_path
            request.session['ref_video_name'] = request.FILES['ref_video'].name
            request.session.pop('template_id', None)

            ref_thumbs, ref_total = _extract_thumbnails(ref_path)
            ref_start_pct, ref_end_pct = _detect_and_cache(ref_path, 'ref_sequence_json')

            response_data['ref_frames']    = ref_thumbs
            response_data['ref_total']     = ref_total
            response_data['ref_start_pct'] = ref_start_pct
            response_data['ref_end_pct']   = ref_end_pct

        return JsonResponse(response_data)

    except Exception as exc:
        return JsonResponse({'error': str(exc)}, status=500)


# ── Compare — step 2: run full analysis ───────────────────────────────────────

@login_required
def compare(request):
    if request.method == 'POST':
        user_path   = request.session.get('user_video_path')
        template_id = request.session.get('template_id')
        ref_path    = request.session.get('ref_video_path')

        if not user_path or not os.path.exists(user_path):
            messages.error(request, 'Your video was not found. Please upload again.')
            return redirect('compare')

        if not template_id and (not ref_path or not os.path.exists(ref_path)):
            messages.error(request, 'Reference video was not found. Please upload again.')
            return redirect('compare')

        user_start_pct = float(request.POST.get('user_start_pct', 0))
        user_end_pct   = float(request.POST.get('user_end_pct',  100))
        ref_start_pct  = float(request.POST.get('ref_start_pct',  0))
        ref_end_pct    = float(request.POST.get('ref_end_pct',   100))
        # Slider 1=Lenient→scale 0.60, 20=Strict→scale 0.03; invert so high=strict
        dtw_scale = (21 - int(request.POST.get('dtw_scale', 1))) / 33.0

        try:
            extractor = PoseExtractor()

            # Reuse cached sequence from Step 1 if available, otherwise re-extract
            user_seq_json = request.session.get('user_sequence_json')
            if user_seq_json:
                user_seq = _deserialize_template_sequence(user_seq_json)
            else:
                user_seq = extractor.process_video(user_path, annotate=False, max_frames=300)

            if len(user_seq.frames) < 5:
                messages.error(request, 'Not enough pose frames detected in your video.')
                return redirect('compare')

            user_seq = _trim_sequence(user_seq, user_start_pct, user_end_pct)

            if template_id:
                template = get_object_or_404(PlayerTemplate, id=template_id)
                ref_seq = _deserialize_template_sequence(template.sequence_json)
                ref_name = f'{template.name} (Template)'
            else:
                ref_seq_json = request.session.get('ref_sequence_json')
                if ref_seq_json:
                    ref_seq = _deserialize_template_sequence(ref_seq_json)
                else:
                    ref_seq = extractor.process_video(ref_path, annotate=False, max_frames=300)
                if len(ref_seq.frames) < 5:
                    messages.error(request, 'Not enough pose frames in the reference video.')
                    return redirect('compare')
                ref_seq = _trim_sequence(ref_seq, ref_start_pct, ref_end_pct)
                ref_name = request.session.get('ref_video_name', 'reference')

            if len(user_seq.frames) < 5 or len(ref_seq.frames) < 5:
                messages.error(request, 'Trimmed selection too short. Widen the range.')
                return redirect('compare')

            raw_weights = {}
            for joint in JOINT_LABELS:
                raw_val = request.POST.get(f'weight_{joint}')
                if raw_val is not None:
                    val = int(raw_val)
                    if val > 0:
                        raw_weights[joint] = val

            joint_weights = None
            if raw_weights:
                total = sum(raw_weights.values())
                joint_weights = {j: v / total for j, v in raw_weights.items()}

            scorer = ConsistencyScorer(joint_weights=joint_weights, dtw_scale=dtw_scale)
            report = scorer.compare(ref_seq, user_seq)

            joint_scores_data = [
                {
                    'joint':                js.joint,
                    'label':                JOINT_LABELS.get(js.joint, js.joint),
                    'score':                round(js.score, 1),
                    'dtw_distance':         round(js.dtw_distance, 4),
                    'weight':               round(js.weight * 100, 1),
                    'is_most_inconsistent': js.is_most_inconsistent,
                }
                for js in report.joint_scores if js.weight > 0
            ]

            analysis_session = AnalysisSession.objects.create(
                user=request.user,
                ref_video_name=ref_name,
                user_video_name=request.session.get('user_video_name', 'your shot'),
                overall_score=report.overall_score,
                grade=report.grade,
                most_inconsistent_joint=report.most_inconsistent_joint,
                feedback_json=json.dumps(report.feedback),
                joint_scores_json=json.dumps(joint_scores_data),
                chart_score_card=_fig_to_base64(plot_score_card(report)),
                chart_radar=_fig_to_base64(plot_radar(report)),
                chart_joint_bars=_fig_to_base64(plot_joint_bars(report)),
                chart_angle_curves=_fig_to_base64(plot_angle_curves(ref_seq, user_seq)),
            )
            return redirect('results', session_id=analysis_session.id)

        finally:
            for path in filter(None, [user_path, ref_path if not template_id else None]):
                try:
                    os.unlink(path)
                except Exception:
                    pass
            for key in ('user_video_path', 'ref_video_path', 'user_video_name',
                        'ref_video_name', 'template_id',
                        'user_sequence_json', 'ref_sequence_json'):
                request.session.pop(key, None)

    templates = PlayerTemplate.objects.all()
    return render(request, 'shot_analyzer/compare.html', {
        'joint_labels':     JOINT_LABELS,
        'player_templates': templates,
    })


# ── Results ───────────────────────────────────────────────────────────────────

@login_required
def results(request, session_id):
    session = get_object_or_404(AnalysisSession, id=session_id, user=request.user)
    return render(request, 'shot_analyzer/results.html', {
        'session':      session,
        'feedback':     json.loads(session.feedback_json),
        'joint_scores': json.loads(session.joint_scores_json),
        'joint_labels': JOINT_LABELS,
    })


# ── Detect shots ──────────────────────────────────────────────────────────────

@login_required
def detect_shots(request):
    """AJAX endpoint: upload a long video, detect individual shooting motions,
    return detected segments as JSON with base64 thumbnails."""
    if request.method == 'GET':
        return render(request, 'shot_analyzer/detect.html')

    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    if 'video' not in request.FILES:
        return JsonResponse({'error': 'Video file required.'}, status=400)

    video_path = _save_temp_video(request.FILES['video'])
    try:
        detector = ShotDetector(
            min_knee_drop_deg=float(request.POST.get('min_knee_drop', 15)),
        )
        full_seq, segments = detector.detect_from_video(video_path)

        if not segments:
            return JsonResponse({'segments': [], 'message': 'No shooting motions detected. Try lowering the sensitivity threshold.'})

        results_list = []
        for i, seg in enumerate(segments):
            thumb_b64 = None
            if seg.thumbnail is not None:
                _, buf = cv2.imencode('.jpg', seg.thumbnail, [cv2.IMWRITE_JPEG_QUALITY, 75])
                thumb_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')

            results_list.append({
                'index':       i + 1,
                'start_frame': seg.start_frame,
                'end_frame':   seg.end_frame,
                'start_sec':   round(seg.start_sec, 2),
                'end_sec':     round(seg.end_sec, 2),
                'duration_sec': round(seg.duration_sec, 2),
                'thumbnail':   thumb_b64,
            })

        return JsonResponse({'segments': results_list})

    except Exception as exc:
        return JsonResponse({'error': str(exc)}, status=500)
    finally:
        try:
            os.unlink(video_path)
        except Exception:
            pass
@login_required
def process_frame_viewer(request):
    """AJAX endpoint: upload a video, run MediaPipe on every frame, return
    annotated frame images (base64 JPEG) and per-frame joint angles as JSON."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    if 'video' not in request.FILES:
        return JsonResponse({'error': 'Video file required.'}, status=400)

    video_path = _save_temp_video(request.FILES['video'])
    try:
        extractor = PoseExtractor()
        sequence = extractor.process_video(video_path, annotate=True, max_frames=300)

        if not sequence.frames:
            return JsonResponse({'error': 'No pose detected in video. Check lighting and camera angle.'}, status=400)

        frames_payload = []
        for fd in sequence.frames:
            img_b64 = None
            if fd.image is not None:
                h, w = fd.image.shape[:2]
                target_w = 640
                thumb = cv2.resize(fd.image, (target_w, int(h * target_w / w)))
                _, buf = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 68])
                img_b64 = base64.b64encode(buf.tobytes()).decode('utf-8')

            clean_angles = {}
            for joint_name, angle_val in fd.angles.items():
                if angle_val is None or (isinstance(angle_val, float) and math.isnan(angle_val)):
                    clean_angles[joint_name] = None
                else:
                    clean_angles[joint_name] = round(float(angle_val), 1)

            frames_payload.append({
                'idx':    fd.frame_idx,
                'img':    img_b64,
                'angles': clean_angles,
            })

        return JsonResponse({
            'frames': frames_payload,
            'fps':    round(sequence.fps, 2),
            'total':  len(frames_payload),
        })

    except Exception as exc:
        return JsonResponse({'error': str(exc)}, status=500)
    finally:
        try:
            os.unlink(video_path)
        except Exception:
            pass


# ── History ───────────────────────────────────────────────────────────────────

@login_required
def history(request):
    sessions = AnalysisSession.objects.filter(user=request.user)
    return render(request, 'shot_analyzer/history.html', {'sessions': sessions})


# ── Training ──────────────────────────────────────────────────────────────────

@login_required
def training(request):
    personal_model = _get_or_create_personal_model(request.user)

    if request.method == 'POST':
        action = request.POST.get('action')

        if action == 'add_sample':
            form = TrainingSampleForm(request.POST, request.FILES)
            if form.is_valid():
                video_path = _save_temp_video(request.FILES['video'])
                try:
                    extractor = PoseExtractor()
                    seq = extractor.process_video(video_path, annotate=False, max_frames=300)
                    if len(seq.frames) < 5:
                        messages.error(request, 'Not enough pose frames detected. Make sure your full body is visible.')
                    else:
                        features = featurize(seq)
                        TrainingSample.objects.create(
                            user=request.user,
                            video_name=request.FILES['video'].name,
                            label=int(form.cleaned_data['label']),
                            features_json=json.dumps(features.tolist()),
                            sequence_json=serialize_sequence(seq),
                        )
                        n_made   = TrainingSample.objects.filter(user=request.user, label=1).count()
                        n_missed = TrainingSample.objects.filter(user=request.user, label=0).count()
                        personal_model.n_samples = n_made + n_missed
                        personal_model.n_made    = n_made
                        personal_model.n_missed  = n_missed
                        personal_model.save(update_fields=['n_samples', 'n_made', 'n_missed'])
                        messages.success(request, f'Sample added! Total: {n_made + n_missed} ({n_made} made, {n_missed} missed)')
                finally:
                    try:
                        os.unlink(video_path)
                    except Exception:
                        pass
            else:
                messages.error(request, 'Invalid form submission.')

        elif action == 'start_training':
            if personal_model.training_status != 'running':
                personal_model.training_status = 'running'
                personal_model.training_message = 'Queued...'
                personal_model.save(update_fields=['training_status', 'training_message'])
                start_training_thread(request.user.id)

        elif action == 'clear_samples':
            TrainingSample.objects.filter(user=request.user).delete()
            personal_model.n_samples = 0
            personal_model.n_made    = 0
            personal_model.n_missed  = 0
            personal_model.save(update_fields=['n_samples', 'n_made', 'n_missed'])
            messages.success(request, 'All training samples cleared.')

        return redirect('training')

    samples = TrainingSample.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'shot_analyzer/training.html', {
        'personal_model': personal_model,
        'samples': samples,
        'form': TrainingSampleForm(),
        'can_train': personal_model.n_made >= 3 and personal_model.n_missed >= 3,
        'joint_labels': JOINT_LABELS,
    })


@login_required
def training_status_api(request):
    """AJAX endpoint: returns current training status as JSON."""
    personal_model = _get_or_create_personal_model(request.user)
    return JsonResponse({
        'status':     personal_model.training_status,
        'message':    personal_model.training_message,
        'accuracy':   personal_model.accuracy_pct,
        'trained_at': personal_model.trained_at.isoformat() if personal_model.trained_at else None,
    })


@login_required
def consistency_preview(request):
    """Step 1: save video to session, return thumbnail frames for trim preview."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    if 'video' not in request.FILES:
        return JsonResponse({'error': 'Video required.'}, status=400)

    old_path = request.session.get('consistency_video_path')
    if old_path and os.path.exists(old_path):
        try:
            os.unlink(old_path)
        except Exception:
            pass

    video_path = _save_temp_video(request.FILES['video'])
    request.session['consistency_video_path'] = video_path

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    n = 21
    thumbs = []
    for i in range(n):
        frame_idx = int(i / (n - 1) * (total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            thumb = cv2.resize(frame, (240, int(h * 240 / w)))
            _, buf = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 65])
            thumbs.append(base64.b64encode(buf.tobytes()).decode())
        else:
            thumbs.append(None)
    cap.release()

    return JsonResponse({'frames': thumbs, 'total': total})


@login_required
def consistency_check(request):
    """Step 2: run consistency scoring using the cached video + trim/weight/strictness params."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    personal_model = _get_or_create_personal_model(request.user)
    if not personal_model.reference_sequence_json:
        return JsonResponse({'error': 'No personal reference yet. Train your model first.'}, status=400)

    video_path = request.session.get('consistency_video_path')
    if not video_path or not os.path.exists(video_path):
        return JsonResponse({'error': 'Video not found. Please re-upload.'}, status=400)

    start_pct = float(request.POST.get('start_pct', 0))
    end_pct   = float(request.POST.get('end_pct',  100))
    dtw_scale = (21 - int(request.POST.get('dtw_scale', 1))) / 33.0

    raw_weights = {}
    for joint in JOINT_LABELS:
        val = request.POST.get(f'weight_{joint}')
        if val is not None:
            v = int(val)
            if v > 0:
                raw_weights[joint] = v
    joint_weights = None
    if raw_weights:
        total_w = sum(raw_weights.values())
        joint_weights = {j: v / total_w for j, v in raw_weights.items()}

    try:
        extractor = PoseExtractor()
        user_seq  = extractor.process_video(video_path, annotate=False, max_frames=300)

        if len(user_seq.frames) < 5:
            return JsonResponse({'error': 'Not enough pose frames detected. Make sure your full body is visible.'}, status=400)

        user_seq = _trim_sequence(user_seq, start_pct, end_pct)

        if len(user_seq.frames) < 5:
            return JsonResponse({'error': 'Trimmed selection too short. Widen the range.'}, status=400)

        ref_seq = _deserialize_template_sequence(personal_model.reference_sequence_json)
        scorer  = ConsistencyScorer(joint_weights=joint_weights, dtw_scale=dtw_scale)
        report  = scorer.compare(ref_seq, user_seq)

        return JsonResponse({
            'overall_score': report.overall_score,
            'grade':         report.grade,
            'worst_joint':   report.most_inconsistent_joint,
            'feedback':      report.feedback,
            'joint_scores':  [
                {'joint': js.joint, 'label': JOINT_LABELS.get(js.joint, js.joint),
                 'score': js.score, 'is_worst': js.is_most_inconsistent}
                for js in report.joint_scores if js.weight > 0
            ],
        })

    except Exception as exc:
        return JsonResponse({'error': str(exc)}, status=500)


# ── Score ─────────────────────────────────────────────────────────────────────

@login_required
def score(request):
    personal_model = _get_or_create_personal_model(request.user)

    if not personal_model.is_trained:
        return render(request, 'shot_analyzer/score.html', {
            'not_trained': True,
            'personal_model': personal_model,
        })

    if request.method == 'POST':
        form = ScoreShotForm(request.POST, request.FILES)
        if form.is_valid():
            video_path = _save_temp_video(request.FILES['video'])
            try:
                extractor = PoseExtractor()
                seq = extractor.process_video(video_path, annotate=False, max_frames=300)
                if len(seq.frames) < 5:
                    messages.error(request, 'Not enough pose frames detected.')
                    return render(request, 'shot_analyzer/score.html', {
                        'form': form, 'personal_model': personal_model,
                    })

                features = featurize(seq)
                fitter = ShotModelFitter()
                prediction = fitter.predict(bytes(personal_model.model_data), features)

                return render(request, 'shot_analyzer/score.html', {
                    'form': form,
                    'personal_model': personal_model,
                    'prediction': prediction,
                    'video_name': request.FILES['video'].name,
                })
            finally:
                try:
                    os.unlink(video_path)
                except Exception:
                    pass
    else:
        form = ScoreShotForm()

    return render(request, 'shot_analyzer/score.html', {
        'form': form,
        'personal_model': personal_model,
    })
