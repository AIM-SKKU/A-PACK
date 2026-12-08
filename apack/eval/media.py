"""Media helpers for video audio-track detection and multimodal conversation items."""
from __future__ import annotations

from typing import Any, Dict


def check_video_has_audio(video_path: str) -> bool:
    """Return True if ``video_path`` contains at least one audio stream."""
    # Prefer PyAV (lightweight, fast metadata probe).
    try:
        import av

        with av.open(video_path) as container:
            return len(container.streams.audio) > 0
    except Exception:
        pass

    # Fallback to moviepy (supports both 1.x `moviepy.editor` and 2.x `moviepy`).
    try:
        try:
            from moviepy.editor import VideoFileClip
        except ImportError:
            from moviepy import VideoFileClip

        clip = VideoFileClip(video_path)
        has_audio = clip.audio is not None
        clip.close()
        return has_audio
    except Exception:
        return False


def build_video_element(
    video_path: str,
    *,
    max_frames: int = 128,
    max_pixels: int = 100352,
) -> Dict[str, Any]:
    """Construct a ``qwen_omni_utils`` video element with canonical frame/pixel caps."""
    ele: Dict[str, Any] = {"type": "video", "video": video_path}
    if max_frames and int(max_frames) > 0:
        ele["max_frames"] = int(max_frames)
    if max_pixels and int(max_pixels) > 0:
        ele["max_pixels"] = int(max_pixels)
    return ele
