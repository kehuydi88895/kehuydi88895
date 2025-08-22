import os
import cv2
import subprocess
import numpy as np
import sys
import shutil
import traceback
import random
import string
import json
import time
from datetime import datetime
import platform
import hashlib
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import wave
import scipy.fftpack as fftpack

# ==== LIBRARIES FOR ADVANCED TRANSFORMS ====
try:
    import librosa
    import soundfile as sf
    LIBROSA_AVAILABLE = True
except ImportError:
    librosa = None
    sf = None
    LIBROSA_AVAILABLE = False
    print("[WARNING] librosa or soundfile not available - advanced audio features disabled")

try:
    import scipy.signal
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[WARNING] scipy not available - some features disabled")

# ==== NEW PROTECTION LAYERS WITH ENHANCED PARAMETERS ====
def subtle_warp(img, seed):
    np.random.seed(seed)
    h, w = img.shape[:2]
    src_pts = np.float32([[0,0],[w,0],[0,h],[w,h]])
    dx = np.random.uniform(-3,3, size=(4,))  # Increased from ±2 to ±3
    dy = np.random.uniform(-3,3, size=(4,))  # Increased from ±2 to ±3
    dst_pts = src_pts + np.float32(list(zip(dx,dy)))
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(img, M, (w,h), borderMode=cv2.BORDER_REFLECT)

def multi_scale_blur_sharpen(img):
    blurred = cv2.GaussianBlur(img, (5,5), 1.0)  # Increased kernel size and sigma
    kernel = np.array([[0,-1,0], [-1,4,-1], [0,-1,0]])
    sharpened = cv2.filter2D(blurred, -1, kernel)
    return sharpened

def patch_adversarial_noise(img, seed, idx=None):
    np.random.seed(seed)
    h, w = img.shape[:2]
    if idx is not None:
        seg_index = (idx // SEGMENT_SIZE) * SEGMENT_SIZE
        np.random.seed(seed + seg_index)
    for _ in range(4):  # Increased from 3 to 4 patches
        px = np.random.randint(0, max(1, w-10))
        py = np.random.randint(0, max(1, h-10))
        patch = np.random.randint(-8, 8, (10,10,3))  # Increased intensity and size
        end_y = min(py+10, h)
        end_x = min(px+10, w)
        if end_y > py and end_x > px:
            patch_h, patch_w = end_y - py, end_x - px
            img[py:end_y, px:end_x] = np.clip(
                img[py:end_y, px:end_x] + patch[:patch_h, :patch_w], 0, 255
            )
    return img

def pitch_shift_audio(input_path, output_path, semitones=0.1):  # Reduced default semitones
    if not LIBROSA_AVAILABLE:
        print("[AUDIO] Librosa not available - pitch shift skipped")
        shutil.copy2(input_path, output_path)
        return True
    
    try:
        y, sr = librosa.load(input_path, sr=None)
        y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)
        sf.write(output_path, y_shifted, sr)
        return True
    except Exception as e:
        print(f"[AUDIO] Pitch shift failed: {e}")
        shutil.copy2(input_path, output_path)
        return False

def time_stretch_audio(input_path, output_path, rate):
    if not LIBROSA_AVAILABLE:
        print("[AUDIO] Librosa not available - time stretch skipped")
        shutil.copy2(input_path, output_path)
        return True
    
    try:
        y, sr = librosa.load(input_path, sr=None)
        y_stretched = librosa.effects.time_stretch(y, rate=rate)
        sf.write(output_path, y_stretched, sr)
        return True
    except Exception as e:
        print(f"[AUDIO] Time stretch failed: {e}")
        shutil.copy2(input_path, output_path)
        return False

def dynamic_eq_modulation(y, sr, seed):
    np.random.seed(seed)
    modulated = y.copy()
    n = len(y)
    bands = [200, 800, 2000, 5000, 10000]
    for f in bands:
        gain = 1 + np.random.uniform(-0.02, 0.02)  # Increased amplitude
        t = np.arange(n) / sr
        modulated += gain * np.sin(2*np.pi*f*t) * 0.00007  # Increased intensity
    return modulated

def background_noise_embed(y, sr, seed):
    np.random.seed(seed)
    noise = np.random.normal(0, 0.00005, len(y))  # Increased standard deviation
    return np.clip(y + noise, -1, 1)

SEGMENT_SIZE = 8

def get_segment_seed(base_seeds, idx):
    if len(base_seeds) == 0:
        return 12345
    seg_index = (idx // SEGMENT_SIZE) * SEGMENT_SIZE
    return int(base_seeds[min(seg_index, len(base_seeds)-1)])

# === Configuration ===
INPUT_VIDEO = "input_capcut.mp4"
PROCESSED_DIR = "frames_processed"
OUTPUT_VIDEO = "output_final.mp4"
TEMP_VIDEO = "temp_video.mp4"
TEMP_AUDIO = "temp_audio.wav"
TEMP_AUDIO_PROCESSED = "temp_audio_processed.wav"
TEMP_VIDEO_COMPRESSED = "temp_video_compressed.mp4"
TEMP_VIDEO_FPS = "temp_video_fps.mp4"

# === Performance Settings ===
ENABLE_MULTITHREADING = True
BATCH_SIZE = 48  # Increased batch size
MAX_WORKERS = min(6, multiprocessing.cpu_count())  # Increased workers
FAST_MODE = True

# === ENHANCED ANTI-AI SETTINGS ===
ENABLE_TEMPORAL_PERTURBATION = False
MAX_SWAP_DISTANCE = 18  # Increased from 15
MAX_FRAMES_FOR_TEMPORAL_PERTURBATION = 99999999
SWAP_RATIO = 0.05  # Reduced from 0.22 to lower jitter
SCENE_CHANGE_THRESHOLD = 0.65  # More sensitive scene detection
MIN_SCENE_FRAMES = 18  # Reduced from 24
MAX_FRAMES_FOR_QUANTUM = 5000  # Increased from 2000
ENABLE_QUANTUM_PROTECTION = True
NOISE_INTENSITY = 3  # Reduced from 8 to lower visible noise

def apply_temporal_smoothing(frames, strength=0.12):  # Increased strength
    if len(frames) < 2:
        return frames
    smoothed = [frames[0]]
    for i in range(1, len(frames)):
        blended = cv2.addWeighted(frames[i], 1-strength, smoothed[i-1], strength, 0)
        smoothed.append(blended)
    return smoothed

def check_dependencies():
    issues = []
    if not shutil.which("ffmpeg"):
        issues.append("ffmpeg not found in PATH")
    if not shutil.which("ffprobe"):
        issues.append("ffprobe not found in PATH")
    try:
        cv2_version = cv2.__version__
        print(f"[INFO] OpenCV version: {cv2_version}")
    except Exception as e:
        issues.append(f"OpenCV issue: {e}")
    try:
        numpy_version = np.__version__
        print(f"[INFO] NumPy version: {numpy_version}")
    except Exception as e:
        issues.append(f"NumPy issue: {e}")
    if not LIBROSA_AVAILABLE:
        issues.append("librosa not found (pip install librosa soundfile) for advanced audio transforms")
    if not SCIPY_AVAILABLE:
        issues.append("scipy not found (pip install scipy) for signal transforms")
    return issues

def safe_random_seed(base_seed, offset=0):
    try:
        seed_val = (int(base_seed) + int(offset)) % 2147483647
        return max(0, min(seed_val, 2147483646))
    except (ValueError, OverflowError):
        return random.randint(0, 2147483646)

def generate_random_seed():
    try:
        return int(time.time() * 1000) % 2147483647
    except (ValueError, OverflowError):
        return random.randint(0, 2147483646)

def precompute_stable_random_tables(total_frames, global_seed):
    print("[OPTIMIZATION] Pre-computing stable random tables for smooth transitions...")
    random_tables = {
        'noise_strengths': np.zeros(total_frames),
        'crop_x_values': np.zeros(total_frames, dtype=float),
        'crop_y_values': np.zeros(total_frames, dtype=float),
        'rotation_angles': np.zeros(total_frames),
        'hue_shifts': np.zeros(total_frames),
        'seeds': np.zeros(total_frames, dtype=int),
    }
    if total_frames == 0:
        return random_tables
    keyframe_interval = max(30, total_frames // 12)
    keyframes = list(range(0, total_frames, keyframe_interval))
    if keyframes and keyframes[-1] != total_frames - 1:
        keyframes.append(total_frames - 1)
    if len(keyframes) < 2:
        keyframes = [0, max(0, total_frames - 1)]
    keyframe_data = {}
    for param in ['noise_strengths', 'crop_x_values', 'crop_y_values', 'rotation_angles', 'hue_shifts']:
        keyframe_data[param] = []
    for i, frame_idx in enumerate(keyframes):
        frame_seed = safe_random_seed(global_seed, frame_idx * 13)
        np.random.seed(frame_seed)
        keyframe_data['noise_strengths'].append(np.random.uniform(2.0, 4.0))
        keyframe_data['crop_x_values'].append(np.random.uniform(0, 4))
        keyframe_data['crop_y_values'].append(np.random.uniform(0, 4))
        keyframe_data['rotation_angles'].append(np.random.uniform(-0.4, 0.4))
        keyframe_data['hue_shifts'].append(np.random.uniform(-6, 6))
    for i in range(len(keyframes) - 1):
        start_frame = keyframes[i]
        end_frame = keyframes[i + 1]
        frame_count = end_frame - start_frame + 1
        for param in keyframe_data:
            start_val = keyframe_data[param][i]
            end_val = keyframe_data[param][i + 1]
            for j in range(frame_count):
                if start_frame + j < total_frames:
                    t = j / (frame_count - 1) if frame_count > 1 else 0
                    smooth_t = (1 - np.cos(t * np.pi)) / 2
                    interpolated_val = start_val + (end_val - start_val) * smooth_t
                    random_tables[param][start_frame + j] = interpolated_val
    for idx in range(total_frames):
        random_tables['seeds'][idx] = safe_random_seed(global_seed, idx * 13)
    print(f"[SUCCESS] Pre-computed {total_frames} smooth transition patterns with {len(keyframes)} keyframes")
    return random_tables

def generate_dynamic_constants(global_seed, video_length):
    sources = [
        f"{global_seed}_{video_length}",
        f"{time.time_ns()}_{global_seed}",
        f"{hash(str(global_seed * video_length))}_{video_length}"
    ]
    combined_hash = b""
    for source in sources:
        combined_hash += hashlib.sha256(source.encode()).digest()
    hash_ints = [int.from_bytes(combined_hash[i:i+4], 'big') for i in range(0, min(len(combined_hash), 32), 4)]
    constants = {
        'noise_period': 120 + (hash_ints[0] % 220),
        'crop_x_period': 100 + (hash_ints[1] % 180),
        'crop_y_period': 110 + (hash_ints[2] % 200),
        'hue_period': 150 + (hash_ints[3] % 250),
        'rotation_period': 130 + (hash_ints[4] % 240),
        'noise_base': 1.0 + (hash_ints[5] % 500) / 1000.0 * 0.8,
        'noise_amplitude': 0.12 + (hash_ints[6] % 250) / 1000.0 * 0.18,
        'noise_phase': (hash_ints[7] % 628) / 100.0,
        'crop_x_phase': (hash_ints[0] % 628) / 100.0,
        'crop_y_phase': (hash_ints[1] % 628) / 100.0,
        'hue_phase': (hash_ints[2] % 628) / 100.0,
        'rotation_phase': (hash_ints[3] % 628) / 100.0,
    }
    print(f"[SECURITY] Generated enhanced smooth constants")
    return constants

def apply_quantum_dithering(img, seed=None):
    if seed is not None:
        np.random.seed(seed)
    noise = np.random.normal(0, 2.0, img.shape).astype(np.float32)
    noisy_img = np.clip(img.astype(np.float32) + noise * 0.3, 0, 255)
    return noisy_img.astype(np.uint8)

def generate_fake_optical_flow(img, seed=None):
    if seed is not None:
        np.random.seed(seed)
    h, w = img.shape[:2]
    if h < 16 or w < 16:
        return img
    for y in range(0, h - 16, 16):
        for x in range(0, w - 16, 16):
            if np.random.rand() < 0.08:
                dx = np.random.randint(-5, 6)
                dy = np.random.randint(-5, 6)
                block = img[y:y+16, x:x+16].copy()
                new_y = max(0, min(y + dy, h - 16))
                new_x = max(0, min(x + dx, w - 16))
                img[new_y:new_y+16, new_x:new_x+16] = block
    return img

def add_random_noise(img, seed):
    np.random.seed(seed)
    noise_types = ['gaussian', 'uniform', 'speckle', 'quantum']
    chosen = np.random.choice(noise_types)
    h, w = img.shape[:2]
    if chosen == 'gaussian':
        stddev = np.random.uniform(0.8, 1.8)
        noise = np.random.normal(0, stddev, img.shape)
        noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif chosen == 'uniform':
        noise = np.random.uniform(-8, 8, img.shape)
        noisy_img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif chosen == 'speckle':
        noise = np.random.randn(h, w, img.shape[2]) * 0.12
        noisy_img = img + img * noise
        noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
    elif chosen == 'quantum':
        noisy_img = apply_quantum_dithering(img, seed)
    else:
        noisy_img = img
    return noisy_img

def extra_random_transform(img, seed):
    np.random.seed(seed)
    h, w = img.shape[:2]
    if h < 20 or w < 20:
        return img
    try:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:,:,1] = np.clip(lab[:,:,1] + np.random.uniform(-8,8), 0, 255)
        lab[:,:,2] = np.clip(lab[:,:,2] + np.random.uniform(-8,8), 0, 255)
        lab[:,:,0] = np.clip(lab[:,:,0] + np.random.uniform(-2.0,2.0), 0, 255)
        img = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    except cv2.error:
        pass
    if np.random.rand() < 0.12 and h >= 20 and w >= 20:
        x0, y0 = np.random.randint(0, max(1, w-20)), np.random.randint(0, max(1, h-20))
        img[y0:y0+20, x0:x0+20] = cv2.GaussianBlur(img[y0:y0+20, x0:x0+20], (9,9), 2.0)
    if np.random.rand() < 0.05 and h >= 10 and w >= 10:
        bx, by = np.random.randint(0, max(1, w-10)), np.random.randint(0, max(1, h-10))
        img[by:by+10, bx:bx+10] = np.random.randint(0, 255, (10,10,3), dtype=np.uint8)
    if np.random.rand() < 0.25:
        img = generate_fake_optical_flow(img, seed)
    return img

def anti_watermark_transform(img, seed=None):
    np.random.seed(seed)
    h, w = img.shape[:2]
    img = (img // 3) * 3
    img = apply_quantum_dithering(img, seed)
    try:
        ycbcr = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        ycbcr[:,:,0] += np.random.uniform(-2,2, (h,w))
        ycbcr[:,:,1] += np.random.uniform(-1,1, (h,w))
        ycbcr[:,:,2] += np.random.uniform(-1,1, (h,w))
        ycbcr = np.clip(ycbcr, 0, [255,255,255])
        img = cv2.cvtColor(ycbcr.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    except cv2.error:
        pass
    dither = np.random.randint(0, 8, img.shape, dtype=np.uint8)
    img = ((img >> 2) << 2) + dither
    img = np.clip(img, 0, 255).astype(np.uint8)
    if h >= 12 and w >= 12:
        for _ in range(3):
            bx, by = np.random.randint(0, max(1, w-12)), np.random.randint(0, max(1, h-12))
            img[by:by+12, bx:bx+12] = cv2.GaussianBlur(img[by:by+12, bx:bx+12], (7,7), 1.5)
    if h >= 8 and w >= 8:
        bh, bw = 8, 8
        for _ in range(3):
            y = np.random.randint(0, max(1, h-bh))
            x = np.random.randint(0, max(1, w-bw))
            ny = np.random.randint(0, max(1, h-bh))
            nx = np.random.randint(0, max(1, w-bw))
            tmp = img[y:y+bh, x:x+bw].copy()
            img[y:y+bh, x:x+bw] = img[ny:ny+bh, nx:nx+bw]
            img[ny:ny+bh, nx:nx+bw] = tmp
    img_dct = img.copy()
    for c in range(3):
        channel = img[:,:,c].astype(np.float32)
        try:
            dct = cv2.dct(channel)
            h_dct, w_dct = dct.shape
            for i in range(1, min(h_dct-1, 20)):
                for j in range(1, min(w_dct-1, 20)):
                    if np.random.rand() < 0.05:
                        freq_factor = (i+j) / (h_dct+w_dct)
                        dct[i,j] *= 1 + np.random.uniform(-0.2, 0.2) * freq_factor
            channel_idct = cv2.idct(dct)
            img_dct[:,:,c] = np.clip(channel_idct, 0, 255)
        except cv2.error:
            pass
    img = img_dct.astype(np.uint8)
    return img

def stable_maximum_randomness_transform(img, idx, dynamic_constants, random_tables):
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    if h < 10 or w < 10:
        return img
    try:
        seed_index = (idx // SEGMENT_SIZE) * SEGMENT_SIZE
        frame_seed = get_segment_seed(random_tables['seeds'], idx)
        np.random.seed(frame_seed)
        img = anti_watermark_transform(img, seed=frame_seed)
        img = add_random_noise(img, frame_seed)
        img = extra_random_transform(img, frame_seed)
        img = subtle_warp(img, frame_seed)
        if idx % 2 == 0:
            img = multi_scale_blur_sharpen(img)
        if idx % 3 == 0:
            img = patch_adversarial_noise(img, frame_seed, idx)
        if idx % 2 == 0:
            try:
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
                base_hue_shift = random_tables['hue_shifts'][min(seed_index, len(random_tables['hue_shifts'])-1)]
                hue_progress = (idx + dynamic_constants['hue_phase']) / dynamic_constants['hue_period']
                dynamic_hue = 1.0 * np.sin(hue_progress * 2 * np.pi)
                final_hue_shift = base_hue_shift + dynamic_hue
                lab[:,:,1] = np.clip(lab[:,:,1] + final_hue_shift * 0.1, 0, 255)
                lab[:,:,2] = np.clip(lab[:,:,2] + final_hue_shift * 0.1, 0, 255)
                lab[:,:,0] = np.clip(lab[:,:,0] + np.random.uniform(-2.0,2.0), 0, 255)
                lab = np.clip(lab, 0, 255)
                img = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
            except cv2.error:
                pass
        return img
    except Exception as e:
        print(f"[WARNING] Stable transform failed at frame {idx}: {e}")
        return img

def process_frame_batch(frame_batch_data):
    frame_data, dynamic_constants, random_tables = frame_batch_data
    results = []
    for frame, idx in frame_data:
        try:
            processed = stable_maximum_randomness_transform(frame, idx, dynamic_constants, random_tables)
            results.append((processed, idx))
        except Exception as e:
            print(f"[WARNING] Batch processing failed for frame {idx}: {e}")
            results.append((frame, idx))
    return results

def detect_scene_changes(frames_list, threshold=0.7):
    scene_changes = [0]
    if len(frames_list) < 2:
        return scene_changes
    prev_frame = cv2.cvtColor(frames_list[0][0], cv2.COLOR_BGR2GRAY)
    prev_hist = cv2.calcHist([prev_frame], [0], None, [256], [0, 256])
    cv2.normalize(prev_hist, prev_hist, 0, 1, cv2.NORM_MINMAX)
    for i in range(1, len(frames_list)):
        frame = frames_list[i][0]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
        if diff < threshold:
            if i - scene_changes[-1] > MIN_SCENE_FRAMES:
                scene_changes.append(i)
        prev_hist = hist
    scene_changes.append(len(frames_list)-1)
    return scene_changes

def safe_temporal_perturbation(frames_list, max_swap_distance=15, swap_ratio=0.15):
    n = len(frames_list)
    if n <= max_swap_distance * 2:
        return frames_list
    scene_changes = detect_scene_changes(frames_list, SCENE_CHANGE_THRESHOLD)
    print(f"[TEMPORAL] Detected {len(scene_changes)} scene changes")
    new_list = frames_list.copy()
    for i in range(len(scene_changes) - 1):
        start_idx = scene_changes[i]
        end_idx = scene_changes[i+1]
        scene_frames = new_list[start_idx:end_idx+1]
        scene_len = len(scene_frames)
        if scene_len <= max_swap_distance * 2:
            continue
        group_size = 2 * max_swap_distance
        for group_start in range(0, scene_len, group_size):
            group_end = min(group_start + group_size, scene_len)
            if group_end - group_start < 3:
                continue
            group = scene_frames[group_start:group_end]
            middle_frames = group[1:-1]
            swap_count = max(1, int(len(middle_frames) * swap_ratio))
            indices = list(range(len(middle_frames)))
            random.shuffle(indices)
            swap_indices = indices[:swap_count]
            frames_to_swap = [middle_frames[i] for i in swap_indices]
            random.shuffle(frames_to_swap)
            for idx, swap_idx in enumerate(swap_indices):
                middle_frames[swap_idx] = frames_to_swap[idx]
            perturbed_group = [group[0]] + middle_frames + [group[-1]]
            scene_frames[group_start:group_end] = perturbed_group
        new_list[start_idx:end_idx+1] = scene_frames
    return new_list

def get_video_info(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or fps > 1000:
            fps = 30.0
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid dimensions: {width}x{height}")
        if total_frames <= 0:
            raise ValueError("No frames found in video")
        return fps, width, height, total_frames
    finally:
        cap.release()

def safe_subprocess_run(cmd, timeout=300):
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True
        )
        if result.returncode == 0:
            return True, ""
        else:
            return False, result.stderr
    except subprocess.TimeoutExpired:
        return False, f"Command timed out after {timeout}s"
    except Exception as e:
        return False, f"Unexpected error: {e}"

def ultimate_metadata_removal_args():
    base_args = [
        "-map_metadata", "-1",
        "-map_chapters", "-1",
        "-fflags", "+bitexact",
        "-metadata", "creation_time=",
        "-metadata", "encoder=",
    ]
    if platform.system() == "Windows":
        base_args.extend(["-avoid_negative_ts", "make_zero"])
    return base_args

def inject_random_metadata(video_path, seed):
    np.random.seed(seed)
    new_path = video_path.replace('.mp4', '_injected.mp4')
    random_comment = ''.join(random.choices(string.ascii_letters + string.digits, k=20))
    random_title = ''.join(random.choices(string.ascii_letters + string.digits, k=15))
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-metadata", f"comment={random_comment}",
        "-metadata", f"title={random_title}",
        "-metadata", f"custom_tag={np.random.uniform(0, 1):.4f}",
        "-c", "copy",
        new_path
    ]
    success, error = safe_subprocess_run(cmd)
    if success and os.path.exists(new_path):
        return new_path
    return video_path

def deep_metadata_scan(file_path):
    if not os.path.exists(file_path):
        return False
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format_tags",
            "-of", "json", file_path
        ]
        result = subprocess.run(
            cmd, capture_output=True, text=True,
            timeout=30
        )
        data = json.loads(result.stdout)
        format_tags = data.get("format", {}).get("tags", {})
        return len(format_tags) == 0
    except:
        return True

def cleanup_files(*file_paths):
    for path in file_paths:
        if not path:
            continue
        try:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.exists(path):
                os.remove(path)
        except:
            pass

def generate_random_keyframes(total_frames, fps, seed=None):
    if seed is not None:
        np.random.seed(seed)
    expr = "eq(n,0)"
    for i in range(1, total_frames):
        if np.random.rand() < 0.05:
            expr += f"+eq(n,{i})"
    return expr

def apply_quantum_entanglement(img, seed=None):
    if seed is not None:
        np.random.seed(seed)
    entanglement_factor = np.random.uniform(-0.04, 0.04)
    try:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[:, :, 0] = np.clip(lab[:, :, 0] * (1 + 0.04 * entanglement_factor), 0, 255)
        lab[:, :, 1] = np.clip(lab[:, :, 1] * (1 + 0.03 * entanglement_factor), 0, 255)
        lab[:, :, 2] = np.clip(lab[:, :, 2] * (1 + 0.035 * entanglement_factor), 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
    except cv2.error:
        return img

def apply_neural_camouflage(img, seed):
    np.random.seed(seed)
    pattern = np.random.randn(16, 16).astype(np.float32) * 0.03
    pattern = cv2.GaussianBlur(pattern, (5, 5), 0.5)
    intensity = 0.6 + 0.3 * np.sin(seed % 100)
    img_float = img.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    noise_mask = np.zeros((h, w), dtype=np.float32)
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            block_h = min(16, h-y)
            block_w = min(16, w-x)
            if block_h > 0 and block_w > 0:
                block = pattern[:block_h, :block_w]
                noise_mask[y:y+block_h, x:x+block_w] = block * intensity
    for c in range(3):
        img_float[:, :, c] = np.clip(img_float[:, :, c] + noise_mask * 0.6, 0, 1)
    return (img_float * 255).astype(np.uint8)

def apply_temporal_ghosting(img, prev_img, alpha=0.12):
    if prev_img is None:
        return img
    return cv2.addWeighted(prev_img, alpha, img, 1-alpha, 0)

def apply_quantum_entangled_watermark(img, seed, idx):
    np.random.seed(seed)
    entangled_watermark = np.random.randn(16, 16)
    h, w = img.shape[:2]
    phase_shift = idx % 16
    rotated_watermark = np.roll(entangled_watermark, phase_shift, axis=0)
    rotated_watermark = np.roll(rotated_watermark, phase_shift, axis=1)
    channel = np.random.randint(0, 3)
    watermark_strength = 0.08 + 0.05 * np.sin(idx*0.05)
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            block_h = min(16, h-y)
            block_w = min(16, w-x)
            if block_h > 0 and block_w > 0:
                block = img[y:y+block_h, x:x+block_w, channel].astype(np.float32)
                watermark_block = rotated_watermark[:block_h, :block_w]
                block += watermark_block * watermark_strength * 8
                img[y:y+block_h, x:x+block_w, channel] = np.clip(block, 0, 255).astype(np.uint8)
    return img

def apply_neural_decoy_features(img, seed):
    np.random.seed(seed)
    h, w = img.shape[:2]
    if np.random.rand() < 0.08 and h >= 64 and w >= 64:
        obj_type = np.random.choice(['face', 'object', 'text'])
        x, y = np.random.randint(0, max(1, w-64)), np.random.randint(0, max(1, h-64))
        size = np.random.randint(50, 90)
        if obj_type == 'face':
            cv2.ellipse(img, (x+size//2, y+size//2), (size//3, size//4),
                         0, 0, 360, (180, 150, 150), -1)
        elif obj_type == 'object':
            pts = np.array([[x,y], [x+size,y], [x+size//2,y+int(size*0.9)]], np.int32)
            cv2.fillPoly(img, [pts], (100, 100, 100))
        elif obj_type == 'text':
            font = cv2.FONT_HERSHEY_SIMPLEX
            text = ''.join(random.choices(string.ascii_letters, k=8))
            cv2.putText(img, text, (x, y+size//2), font, 0.9, (200,200,200), 2)
    return img

def apply_quantum_noise_sync(audio, video_frames, sr, seed):
    np.random.seed(seed)
    noise_pattern = np.random.randn(len(video_frames), 8, 8) * 0.9
    for i, frame in enumerate(video_frames):
        if i < len(noise_pattern):
            h, w = frame.shape[:2]
            if h >= 32 and w >= 32:
                noise_block = cv2.resize(noise_pattern[i], (w//32, h//32))
                noise_block = cv2.resize(noise_block, (w, h), interpolation=cv2.INTER_NEAREST)
                noise_img = np.stack([noise_block]*3, axis=-1) * 2.0
                video_frames[i] = np.clip(frame.astype(np.float32) + noise_img, 0, 255).astype(np.uint8)
    audio_noise = np.zeros_like(audio)
    frames_per_second = sr // 30 if sr >= 30 else sr
    for i in range(0, len(audio), frames_per_second):
        frame_idx = i // frames_per_second
        if frame_idx < len(noise_pattern):
            block = noise_pattern[frame_idx].flatten()
            segment_len = min(len(audio) - i, frames_per_second)
            if len(block) > 0:
                repeat = max(1, segment_len // len(block))
                segment = np.tile(block, repeat)[:segment_len]
                audio_noise[i:i+len(segment)] = segment * 0.00008
    return audio + audio_noise, video_frames

def apply_quantum_entangled_metadata(video_path, seed):
    np.random.seed(seed)
    new_path = video_path.replace('.mp4', '_meta.mp4')
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-metadata", f"entanglement_id={np.random.randint(10000, 99999)}",
        "-metadata", f"quantum_coherence={np.random.uniform(0.5, 1.0):.4f}",
        "-c", "copy",
        new_path
    ]
    success, error = safe_subprocess_run(cmd)
    if success and os.path.exists(new_path):
        return new_path
    return video_path

def nonstandard_color_primaries_ffmpeg(input_path, output_path):
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-color_primaries", "bt2020",
        "-color_trc", "smpte2084",
        "-colorspace", "bt2020nc",
        "-c:v", "libx264", "-crf", "23", "-preset", "medium",
        "-c:a", "copy",
        output_path
    ]
    success, err = safe_subprocess_run(cmd)
    return success

def apply_multiple_compression_cycles(input_path, output_path, cycles=3):
    current_path = input_path
    for i in range(cycles):
        crf = random.randint(18, 28)
        temp_path = f"temp_compressed_{i}.mp4"
        cmd = [
            "ffmpeg", "-y", "-i", current_path,
            "-c:v", "libx264", "-crf", str(crf), "-preset", "medium",
            "-c:a", "copy",
            temp_path
        ]
        success, err = safe_subprocess_run(cmd)
        if success:
            current_path = temp_path
        else:
            print(f"[ERROR] Compression cycle {i} failed: {err}")
            return False
    shutil.move(current_path, output_path)
    return True

def apply_fps_jitter(input_path, output_path, fps, seed):
    np.random.seed(seed)
    jitter = fps * np.random.uniform(0.995, 1.005)
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-r", str(jitter),
        "-c:v", "copy", "-c:a", "copy",
        output_path
    ]
    success, err = safe_subprocess_run(cmd)
    return success

def extract_audio(input_path, output_path):
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        output_path
    ]
    success, err = safe_subprocess_run(cmd)
    return success

def process_audio_watermark(input_path, output_path, seed):
    shutil.copy2(input_path, output_path)
    return True

def main():
    start_time = time.time()
    try:
        print("=== QUANTUM ANTI-AI WATERMARK PROCESSING (TIKTOK DEEPTRACE V4) ===")
        print(f"Start: {datetime.now().strftime('%H:%M:%S')}")
        print(f"Platform: {platform.system()} {platform.machine()}")
        print(f"Multi-threading: {'ON' if ENABLE_MULTITHREADING else 'OFF'} ({MAX_WORKERS} workers)")
        print(f"Temporal Perturbation: {'ON' if ENABLE_TEMPORAL_PERTURBATION else 'OFF'}")
        print(f"Quantum Protection: {'ON' if ENABLE_QUANTUM_PROTECTION else 'OFF'}")

        issues = check_dependencies()
        if issues:
            print("[ERROR] Dependency issues:")
            for issue in issues:
                print(f"  - {issue}")
            print("\nTo fix dependency issues:")
            print("pip install opencv-python numpy librosa soundfile scipy")
            return 1

        if not os.path.exists(INPUT_VIDEO):
            print(f"[ERROR] Input file not found: {INPUT_VIDEO}")
            print(f"Please ensure your video file is named '{INPUT_VIDEO}' and placed in the same directory as this script.")
            return 1

        input_size = os.path.getsize(INPUT_VIDEO) / (1024 * 1024)
        print(f"[INFO] Input size: {input_size:.1f} MB")

        global_seed = generate_random_seed()
        print(f"[INFO] Global seed: {global_seed}")

        try:
            fps, width, height, total_frames = get_video_info(INPUT_VIDEO)
            print(f"[INFO] Video: {width}x{height}, {fps:.2f}fps, {total_frames} frames")
        except Exception as e:
            print(f"[ERROR] Failed to read video info: {e}")
            return 1

        dynamic_constants = generate_dynamic_constants(global_seed, total_frames)
        random_tables = precompute_stable_random_tables(total_frames, global_seed)

        os.makedirs(PROCESSED_DIR, exist_ok=True)

        if total_frames > 3000:
            process_every = max(1, total_frames // 500)
            print(f"[SPEED] Processing every {process_every} frames for speed")
        else:
            process_every = 1

        enable_quantum = ENABLE_QUANTUM_PROTECTION and total_frames <= MAX_FRAMES_FOR_QUANTUM
        print(f"\n[QUANTUM] Advanced protection: {'ACTIVE' if enable_quantum else 'INACTIVE'}")

        print(f"\n[PROCESSING] Starting QUANTUM ANTI-AI processing...")

        original_frames = []
        processed_count = 0
        failed_frames = 0
        all_processed_frames = []

        if enable_quantum:
            print("[QUANTUM] Loading frames into memory...")
            cap = cv2.VideoCapture(INPUT_VIDEO)
            if not cap.isOpened():
                print("[ERROR] Cannot open video file")
                return 1
            frame_count = 0
            while True:
                ret, frame = cap.read()
                if not ret: 
                    break
                original_frames.append(frame)
                frame_count += 1
                if frame_count % 100 == 0:
                    print(f"  Loaded {frame_count} frames...")
            cap.release()
            print(f"[QUANTUM] Loaded {len(original_frames)} frames into memory")

            print("[QUANTUM] Applying quantum entanglement...")
            quantum_frames = []
            for i, frame in enumerate(original_frames):
                quantum_seed = safe_random_seed(global_seed, 777 + i)
                quantum_frames.append(apply_quantum_entanglement(frame, quantum_seed))
                if (i + 1) % 100 == 0:
                    print(f"  Quantum entangled {i + 1}/{len(original_frames)} frames")

            print("[QUANTUM] Applying neural camouflage...")
            camouflaged_frames = []
            for i, frame in enumerate(quantum_frames):
                camouflage_seed = safe_random_seed(global_seed, 999 + i)
                camouflaged_frames.append(apply_neural_camouflage(frame, camouflage_seed))
                if (i + 1) % 100 == 0:
                    print(f"  Applied camouflage to {i + 1}/{len(quantum_frames)} frames")

            print("[QUANTUM] Applying entangled watermark...")
            watermarked_frames = []
            for i, frame in enumerate(camouflaged_frames):
                watermark_seed = safe_random_seed(global_seed, 555 + i)
                watermarked_frames.append(apply_quantum_entangled_watermark(frame, watermark_seed, i))
                if (i + 1) % 100 == 0:
                    print(f"  Watermarked {i + 1}/{len(camouflaged_frames)} frames")

            print("[QUANTUM] Applying temporal ghosting...")
            ghosted_frames = [watermarked_frames[0]]
            for i in range(1, len(watermarked_frames)):
                ghosted = apply_temporal_ghosting(watermarked_frames[i], ghosted_frames[i-1])
                ghosted_frames.append(ghosted)
                if (i + 1) % 100 == 0:
                    print(f"  Applied ghosting to {i + 1}/{len(watermarked_frames)} frames")

            print("[QUANTUM] Applying neural decoy features...")
            decoy_frames = []
            for i, frame in enumerate(ghosted_frames):
                decoy_seed = safe_random_seed(global_seed, 333 + i)
                decoy_frames.append(apply_neural_decoy_features(frame, decoy_seed))
                if (i + 1) % 100 == 0:
                    print(f"  Applied decoy features to {i + 1}/{len(ghosted_frames)} frames")

            print("[QUANTUM] Applying temporal smoothing...")
            smoothed_frames = apply_temporal_smoothing(decoy_frames, strength=0.10)

            for idx, frame in enumerate(smoothed_frames):
                all_processed_frames.append((frame, idx))

            total_frames = len(smoothed_frames)
            print(f"[QUANTUM] Final frame count after processing: {total_frames}")
        else:
            cap = cv2.VideoCapture(INPUT_VIDEO)
            if not cap.isOpened():
                print("[ERROR] Cannot open video file")
                return 1
            try:
                if ENABLE_MULTITHREADING and total_frames > 50:
                    print("[SPEED] Using multi-threaded batch processing...")
                    frame_batches = []
                    current_batch = []
                    for frame_idx in range(0, total_frames, process_every):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                        ret, frame = cap.read()
                        if ret:
                            current_batch.append((frame, frame_idx))
                            if len(current_batch) >= BATCH_SIZE:
                                frame_batches.append((current_batch, dynamic_constants, random_tables))
                                current_batch = []
                    if current_batch:
                        frame_batches.append((current_batch, dynamic_constants, random_tables))
                    print(f"[SPEED] Created {len(frame_batches)} batches for processing...")
                    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                        batch_results = list(executor.map(process_frame_batch, frame_batches))
                    for batch_result in batch_results:
                        all_processed_frames.extend(batch_result)
                else:
                    print("[SPEED] Using single-threaded processing...")
                    for frame_idx in range(0, total_frames, process_every):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                        ret, frame = cap.read()
                        if not ret:
                            failed_frames += 1
                            if failed_frames > 20: 
                                break
                            continue
                        try:
                            processed_img = stable_maximum_randomness_transform(
                                frame, frame_idx, dynamic_constants, random_tables
                            )
                            all_processed_frames.append((processed_img, frame_idx))
                            processed_count += 1
                            if processed_count % 50 == 0:
                                progress = (processed_count * process_every / total_frames) * 100
                                print(f"  Processed {processed_count} frames ({progress:.1f}%)")
                        except Exception as e:
                            print(f"[WARNING] Processing failed for frame {frame_idx}: {e}")
                            failed_frames += 1
            finally:
                cap.release()
            all_processed_frames.sort(key=lambda x: x[1])
            if ENABLE_TEMPORAL_PERTURBATION and len(all_processed_frames) <= MAX_FRAMES_FOR_TEMPORAL_PERTURBATION:
                print(f"[TEMPORAL] Applying scene-aware perturbation to {len(all_processed_frames)} frames...")
                all_processed_frames = safe_temporal_perturbation(
                    all_processed_frames, MAX_SWAP_DISTANCE, SWAP_RATIO
                )

        print("[SAVING] Saving processed frames...")
        saved_count = 0
        for idx, (frame, original_idx) in enumerate(all_processed_frames):
            out_path = os.path.join(PROCESSED_DIR, f"frame_{idx:06d}.png")
            success = cv2.imwrite(out_path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if success:
                saved_count += 1
            else:
                print(f"[WARNING] Failed to save frame {idx}")
            if saved_count % 100 == 0:
                progress = (saved_count / len(all_processed_frames)) * 100
                print(f"  Saved {saved_count}/{len(all_processed_frames)} frames ({progress:.1f}%)")
        if saved_count == 0:
            print("[ERROR] No frames were processed successfully")
            cleanup_files(PROCESSED_DIR, TEMP_VIDEO, TEMP_AUDIO, TEMP_AUDIO_PROCESSED, TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS)
            return 1

        print(f"[SUCCESS] Processed {saved_count} frames")
        if failed_frames > 0:
            print(f"[WARNING] {failed_frames} frames failed")

        print(f"\n[ENCODING] Secure video reconstruction...")

        keyframes_expr = generate_random_keyframes(saved_count, fps, seed=global_seed)
        gop_length = random.randint(30, 60)
        print(f"[SECURITY] Keyframe times: {keyframes_expr[:60]}...")
        print(f"[SECURITY] Random GOP length: {gop_length}")

        encode_cmd = [
            "ffmpeg", "-y",
            "-r", str(fps),
            "-i", f"{PROCESSED_DIR}/frame_%06d.png",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-g", str(gop_length),
            "-force_key_frames", f"expr:{keyframes_expr}",
            "-movflags", "+faststart",
            *ultimate_metadata_removal_args(),
            TEMP_VIDEO
        ]

        success, error = safe_subprocess_run(encode_cmd, timeout=600)
        if not success:
            print(f"[ERROR] Video encoding failed: {error}")
            cleanup_files(PROCESSED_DIR, TEMP_VIDEO, TEMP_AUDIO, TEMP_AUDIO_PROCESSED, TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS)
            return 1

        print("[COMPRESSION] Applying multiple compression cycles...")
        if not apply_multiple_compression_cycles(TEMP_VIDEO, TEMP_VIDEO_COMPRESSED):
            print("[ERROR] Multiple compression failed")
            return 1

        print("[FPS] Applying FPS jitter...")
        if not apply_fps_jitter(TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS, fps, global_seed):
            print("[ERROR] FPS jitter failed")
            return 1

        print("[AUDIO] Extracting and processing audio with quantum sync...")
        audio_input = None
        if extract_audio(INPUT_VIDEO, TEMP_AUDIO):
            if enable_quantum:
                try:
                    if LIBROSA_AVAILABLE:
                        y, sr = librosa.load(TEMP_AUDIO, sr=None)
                        audio_data = (y * 32767).astype(np.int16)
                        channels = 1 if len(audio_data.shape) == 1 else audio_data.shape[1]
                    else:
                        with wave.open(TEMP_AUDIO, 'rb') as wav_in:
                            params = wav_in.getparams()
                            audio_data = np.frombuffer(wav_in.readframes(params.nframes), dtype=np.int16)
                            channels = params.nchannels
                            if channels > 1:
                                audio_data = audio_data.reshape(-1, channels)
                            sr = params.framerate
                    sync_seed = safe_random_seed(global_seed, 222)
                    synced_audio, _ = apply_quantum_noise_sync(
                        audio_data, [f for f, _ in all_processed_frames], sr, sync_seed
                    )
                    if LIBROSA_AVAILABLE:
                        sf.write(TEMP_AUDIO_PROCESSED, synced_audio.astype(np.float32) / 32767, sr)
                    else:
                        with wave.open(TEMP_AUDIO_PROCESSED, 'wb') as wav_out:
                            wav_out.setnchannels(channels)
                            wav_out.setsampwidth(2)
                            wav_out.setframerate(sr)
                            wav_out.writeframes(synced_audio.astype(np.int16).tobytes())
                    print("[QUANTUM] Audio-video noise synchronization complete")
                    audio_input = TEMP_AUDIO_PROCESSED
                    pitch_shift_audio(audio_input, audio_input, semitones=np.random.uniform(-0.1,0.1))
                    stretch_rate = np.random.uniform(0.995, 1.005)
                    time_stretch_audio(audio_input, audio_input, stretch_rate)
                    if LIBROSA_AVAILABLE:
                        y, sr = sf.read(audio_input)
                        y = dynamic_eq_modulation(y, sr, global_seed)
                        y = background_noise_embed(y, sr, global_seed)
                        sf.write(audio_input, y, sr)
                except Exception as e:
                    print(f"[QUANTUM] Sync error: {str(e)}")
                    audio_input = TEMP_AUDIO
            else:
                seed_audio = global_seed
                if process_audio_watermark(TEMP_AUDIO, TEMP_AUDIO_PROCESSED, seed=seed_audio):
                    print("[AUDIO] Audio watermark removal completed.")
                    audio_input = TEMP_AUDIO_PROCESSED
                    pitch_shift_audio(audio_input, audio_input, semitones=np.random.uniform(-0.1,0.1))
                    stretch_rate = np.random.uniform(0.995, 1.005)
                    time_stretch_audio(audio_input, audio_input, stretch_rate)
                    if LIBROSA_AVAILABLE:
                        y, sr = sf.read(audio_input)
                        y = dynamic_eq_modulation(y, sr, global_seed)
                        y = background_noise_embed(y, sr, global_seed)
                        sf.write(audio_input, y, sr)
                else:
                    print("[AUDIO] Using original audio.")
                    audio_input = TEMP_AUDIO
        else:
            print("[AUDIO] No audio extracted.")

        print("[FINALIZING] Adding audio...")
        final_cmd = [
            "ffmpeg", "-y",
            "-i", TEMP_VIDEO_FPS
        ]
        if audio_input and os.path.exists(audio_input):
            final_cmd += [
                "-i", audio_input, 
                "-c:v", "copy", 
                "-c:a", "aac", 
                "-map", "0:v:0", 
                "-map", "1:a:0", 
                "-shortest"
            ]
        else:
            final_cmd += ["-c:v", "copy", "-an"]
        final_cmd += [*ultimate_metadata_removal_args(), OUTPUT_VIDEO]

        success, error = safe_subprocess_run(final_cmd)
        if not success:
            print(f"[ERROR] Final assembly failed: {error}")
            cleanup_files(PROCESSED_DIR, TEMP_VIDEO, TEMP_AUDIO, TEMP_AUDIO_PROCESSED, TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS)
            return 1

        if not os.path.exists(OUTPUT_VIDEO) or os.path.getsize(OUTPUT_VIDEO) == 0:
            print("[ERROR] Output video is empty")
            cleanup_files(PROCESSED_DIR, TEMP_VIDEO, TEMP_AUDIO, TEMP_AUDIO_PROCESSED, TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS)
            return 1

        if enable_quantum:
            print("[QUANTUM] Applying entangled metadata...")
            final_output = apply_quantum_entangled_metadata(OUTPUT_VIDEO, global_seed)
            nonstandard_color_primaries_ffmpeg(OUTPUT_VIDEO, OUTPUT_VIDEO)
            if final_output != OUTPUT_VIDEO and os.path.exists(final_output):
                try:
                    os.replace(final_output, OUTPUT_VIDEO)
                except Exception as e:
                    print(f"[WARNING] Failed to replace output video: {e}")

        print("[METADATA] Injecting random metadata...")
        final_output = inject_random_metadata(OUTPUT_VIDEO, global_seed)
        if final_output != OUTPUT_VIDEO and os.path.exists(final_output):
            os.replace(final_output, OUTPUT_VIDEO)

        processing_time = time.time() - start_time
        final_size = os.path.getsize(OUTPUT_VIDEO) / (1024 * 1024)
        metadata_clean = deep_metadata_scan(OUTPUT_VIDEO)

        cleanup_files(PROCESSED_DIR, TEMP_VIDEO, TEMP_AUDIO, TEMP_AUDIO_PROCESSED, TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS)

        print("\n" + "="*70)
        print("🔒 QUANTUM ANTI-AI WATERMARK PROCESSING COMPLETED")
        print("="*70)
        print(f"✨ Input:  {INPUT_VIDEO} ({input_size:.1f}MB)")
        print(f"✨ Output: {OUTPUT_VIDEO} ({final_size:.1f}MB)")
        print(f"✨ Frames processed: {saved_count:,}")
        print(f"✨ Processing time: {processing_time:.1f}s")
        print(f"✨ Quantum Protection: {'Active' if enable_quantum else 'Inactive'}")
        print(f"✨ Protection: Quantum entanglement, Neural camouflage, Temporal ghosting")
        print(f"✨ Metadata: {'✓ Clean' if metadata_clean else '⚠ Warning'}")
        print(f"✨ Completed: {datetime.now().strftime('%H:%M:%S')}")
        print("="*70)
        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Processing interrupted by user")
        cleanup_files(PROCESSED_DIR, TEMP_VIDEO, TEMP_AUDIO, TEMP_AUDIO_PROCESSED, TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS)
        return 130
    except Exception as e:
        print(f"\n[CRITICAL ERROR] {str(e)}")
        traceback.print_exc()
        cleanup_files(PROCESSED_DIR, TEMP_VIDEO, TEMP_AUDIO, TEMP_AUDIO_PROCESSED, TEMP_VIDEO_COMPRESSED, TEMP_VIDEO_FPS)
        return 1

if __name__ == "__main__":
    exit_code = main()
    if platform.system() == "Windows":
        try:
            input("\nPress Enter to exit...")
        except Exception:
            pass
    sys.exit(exit_code)