import base64
import json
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
from core.pose_extractor import PoseExtractor, ShotSequence, best_shot_segment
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
from .services import start_training_thread


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fig_to_base64(fig) -> str:
    png_bytes = fig_to_bytes(fig)
    plt.close(fig)
    return base64.b64encode(png_bytes).decode('utf-8')


def _save_temp_video(uploaded_file) -> str:
    suffix = os.path.splitext(uploaded_file.name)[-1] or '.mp4'
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    for chunk in uploaded_file.chunks():
        tmp.write(chunk)
    tmp.flush()
    tmp.close()
    return tmp.name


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


def _auto_extract(video_path: str, annotate: bool = True):
    """Process video, auto-detect best shot segment, return (trimmed_seq, segment)."""
    extractor = PoseExtractor()
    return extractor.process_video_auto(video_path, annotate=annotate, max_frames=300)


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
        'personal_model':  personal_model,
        'sample_counts':   sample_counts,
    })


# ── Compare — step 1: upload & preview ───────────────────────────────────────

@login_required
def extract_preview_frames(request):
    """AJAX: save uploaded videos to session, extract thumbnail strips, and run
    auto shot-segment detection so the frontend can highlight which frames were
    selected for analysis."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)

    if 'user_video' not in request.FILES:
        return JsonResponse({'error': 'Your shot video is required.'}, status=400)

    using_template = bool(request.POST.get('template_id'))
    if not using_template and 'ref_video' not in request.FILES:
        return JsonResponse({'error': 'Reference video is required.'}, status=400)

    for key in ('ref_video_path', 'user_video_path'):
        old = request.session.get(key)
        if old and os.path.exists(old):
            try:
                os.unlink(old)
            except Exception:
                pass

    N_THUMBS = 12   # number of thumbnails in the strip

    def _strip_and_segment(video_path):
        from core.pose_extractor import PoseExtractor, best_shot_segment

        cap   = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        thumbs = []
        for i in range(N_THUMBS):
            idx = int(i / (N_THUMBS - 1) * (total - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                h, w   = frame.shape[:2]
                thumb  = cv2.resize(frame, (200, int(h * 200 / w)))
                _, buf = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 65])
                thumbs.append(base64.b64encode(buf.tobytes()).decode('utf-8'))
            else:
                thumbs.append(None)
        cap.release()

        extractor = PoseExtractor()
        full_seq  = extractor.process_video(video_path, annotate=False, max_frames=300)
        n_seq     = len(full_seq.frames)
        if n_seq < 5:
            return thumbs, total, 0.0, 100.0, 0.0, {}

        seg = best_shot_segment(full_seq)
        start_pct, end_pct = seg.as_pct(n_seq)

        def _to_full_pct(local_frame):
            if local_frame is None:
                return None
            return round((seg.start_frame + local_frame) / n_seq * 100, 1)

        local  = seg.phase_boundaries_local()
        phases = {}
        if local.get("loading_frame") is not None:
            phases = {
                "Loading":        _to_full_pct(0),
                "Rising":         _to_full_pct(local["loading_frame"]),
                "Release":        _to_full_pct(local["rising_frame"]),
                "Follow-through": _to_full_pct(local["release_frame"]),
            }

        return thumbs, total, start_pct, end_pct, seg.confidence, phases

    try:
        user_path = _save_temp_video(request.FILES['user_video'])
        request.session['user_video_path'] = user_path
        request.session['user_video_name'] = request.FILES['user_video'].name

        u_thumbs, u_total, u_start, u_end, u_conf, u_phases = _strip_and_segment(user_path)

        response_data = {
            'user_frames':     u_thumbs,
            'user_total':      u_total,
            'user_seg_start':  u_start,
            'user_seg_end':    u_end,
            'user_confidence': round(u_conf * 100),
            'user_phases':     u_phases,
            'user_name':       request.FILES['user_video'].name,
        }

        if using_template:
            request.session['template_id'] = request.POST['template_id']
            request.session.pop('ref_video_path', None)
        else:
            ref_path = _save_temp_video(request.FILES['ref_video'])
            request.session['ref_video_path'] = ref_path
            request.session['ref_video_name'] = request.FILES['ref_video'].name
            request.session.pop('template_id', None)

            r_thumbs, r_total, r_start, r_end, r_conf, r_phases = _strip_and_segment(ref_path)
            response_data.update({
                'ref_frames':     r_thumbs,
                'ref_total':      r_total,
                'ref_seg_start':  r_start,
                'ref_seg_end':    r_end,
                'ref_confidence': round(r_conf * 100),
                'ref_phases':     r_phases,
                'ref_name':       request.FILES['ref_video'].name,
            })

        return JsonResponse(response_data)

    except Exception as exc:
        return JsonResponse({'error': str(exc)}, status=500)


# ── Compare — step 2: run analysis ────────────────────────────────────────────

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

        dtw_scale = int(request.POST.get('dtw_scale', 10))

        try:
            # ── User video: auto-detect shot ──────────────────────────────────
            user_seq, user_seg = _auto_extract(user_path, annotate=True)
            if len(user_seq.frames) < 5:
                messages.error(request, 'Not enough pose frames in your video. Make sure your full body is visible.')
                return redirect('compare')

            # ── Reference: template or uploaded video ─────────────────────────
            ref_seg = None
            if template_id:
                template = get_object_or_404(PlayerTemplate, id=template_id)
                ref_seq  = _deserialize_template_sequence(template.sequence_json)
                ref_name = f'{template.name} (Template)'
                ref_conf_str = 'pre-cropped template'
            else:
                ref_seq, ref_seg = _auto_extract(ref_path, annotate=True)
                if len(ref_seq.frames) < 5:
                    messages.error(request, 'Not enough pose frames in the reference video.')
                    return redirect('compare')
                ref_name     = request.session.get('ref_video_name', 'reference')
                ref_conf_str = f'{ref_seg.confidence:.0%}'

            # ── Joint weights ─────────────────────────────────────────────────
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

            # ── Score ─────────────────────────────────────────────────────────
            scorer = ConsistencyScorer(joint_weights=joint_weights, dtw_scale=dtw_scale)
            report = scorer.compare(ref_seq, user_seq,
                                    user_segment=user_seg,
                                    ref_segment=ref_seg if not template_id else None)

            joint_scores_data = [
                {
                    'joint':                js.joint,
                    'label':                JOINT_LABELS.get(js.joint, js.joint),
                    'score':                round(js.score, 1),
                    'dtw_distance':         round(js.dtw_distance, 1),
                    'weight':               round(js.weight * 100, 1),
                    'is_most_inconsistent': js.is_most_inconsistent,
                }
                for js in report.joint_scores if js.weight > 0
            ]

            report.feedback.append(
                f"🔍 Shot auto-detected — your video: {user_seg.confidence:.0%} confidence, "
                f"reference: {ref_conf_str}"
            )

            analysis_session = AnalysisSession.objects.create(
                user=request.user,
                ref_video_name=ref_name,
                user_video_name=request.session.get('user_video_name', 'your shot'),
                overall_score=report.overall_score,
                grade=report.grade,
                most_inconsistent_joint=report.most_inconsistent_joint,
                most_inconsistent_phase=report.most_inconsistent_phase,
                feedback_json=json.dumps(report.feedback),
                joint_scores_json=json.dumps(joint_scores_data),
                chart_score_card=_fig_to_base64(plot_score_card(report)),
                chart_radar=_fig_to_base64(plot_radar(report)),
                chart_joint_bars=_fig_to_base64(plot_joint_bars(report)),
                chart_angle_curves=_fig_to_base64(plot_angle_curves(ref_seq, user_seq)),
            )
            return redirect('results', session_id=analysis_session.id)

        except Exception as exc:
            messages.error(request, f'Analysis failed: {exc}')
            return redirect('compare')

        finally:
            paths_to_clean = [user_path]
            if not template_id and ref_path:
                paths_to_clean.append(ref_path)
            for path in paths_to_clean:
                try:
                    os.unlink(path)
                except Exception:
                    pass
            for key in ('user_video_path', 'ref_video_path', 'user_video_name',
                        'ref_video_name', 'template_id'):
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
                    seq, seg = _auto_extract(video_path, annotate=False)
                    if len(seq.frames) < 5:
                        messages.error(request, 'Not enough pose frames detected. Make sure your full body is visible.')
                    else:
                        features = featurize(seq)
                        TrainingSample.objects.create(
                            user=request.user,
                            video_name=request.FILES['video'].name,
                            label=int(form.cleaned_data['label']),
                            features_json=json.dumps(features.tolist()),
                        )
                        n_made   = TrainingSample.objects.filter(user=request.user, label=1).count()
                        n_missed = TrainingSample.objects.filter(user=request.user, label=0).count()
                        personal_model.n_samples = n_made + n_missed
                        personal_model.n_made    = n_made
                        personal_model.n_missed  = n_missed
                        personal_model.save(update_fields=['n_samples', 'n_made', 'n_missed'])
                        messages.success(
                            request,
                            f'Sample added! (shot confidence: {seg.confidence:.0%}) '
                            f'Total: {n_made + n_missed} ({n_made} made, {n_missed} missed)'
                        )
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
        'samples':        samples,
        'form':           TrainingSampleForm(),
        'can_train':      personal_model.n_made >= 3 and personal_model.n_missed >= 3,
        'joint_labels':   JOINT_LABELS,
    })


@login_required
def training_status_api(request):
    personal_model = _get_or_create_personal_model(request.user)
    return JsonResponse({
        'status':     personal_model.training_status,
        'message':    personal_model.training_message,
        'accuracy':   personal_model.accuracy_pct,
        'trained_at': personal_model.trained_at.isoformat() if personal_model.trained_at else None,
    })


# ── Score ─────────────────────────────────────────────────────────────────────

@login_required
def score(request):
    personal_model = _get_or_create_personal_model(request.user)

    if not personal_model.is_trained:
        return render(request, 'shot_analyzer/score.html', {
            'not_trained':    True,
            'personal_model': personal_model,
        })

    if request.method == 'POST':
        form = ScoreShotForm(request.POST, request.FILES)
        if form.is_valid():
            video_path = _save_temp_video(request.FILES['video'])
            try:
                seq, seg = _auto_extract(video_path, annotate=False)
                if len(seq.frames) < 5:
                    messages.error(request, 'Not enough pose frames detected.')
                    return render(request, 'shot_analyzer/score.html', {
                        'form': form, 'personal_model': personal_model,
                    })

                features   = featurize(seq)
                fitter     = ShotModelFitter()
                prediction = fitter.predict(bytes(personal_model.model_data), features)

                return render(request, 'shot_analyzer/score.html', {
                    'form':           form,
                    'personal_model': personal_model,
                    'prediction':     prediction,
                    'video_name':     request.FILES['video'].name,
                    'seg_confidence': f'{seg.confidence:.0%}',
                })
            finally:
                try:
                    os.unlink(video_path)
                except Exception:
                    pass
    else:
        form = ScoreShotForm()

    return render(request, 'shot_analyzer/score.html', {
        'form':           form,
        'personal_model': personal_model,
    })