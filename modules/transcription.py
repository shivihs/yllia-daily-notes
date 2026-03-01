"""
modules/transcription.py - Transkrypcja audio przez faster-whisper (lokalna)
"""

import time
import logging
from pathlib import Path
from typing import Any, Dict, Optional


logger = logging.getLogger(__name__)


def load_whisper_model(
    model_size: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
) -> Optional[Any]:
    """
    Ładuje model Whisper z obsługą CUDA.
    Przy braku bibliotek CUDA automatycznie przełącza na CPU z int8.
    """
    try:
        if device == "cuda":
            cuda_paths = [
                ".whisper_env/Lib/site-packages/nvidia/cublas/bin/cublas64_12.dll",
                ".whisper_env/Lib/site-packages/nvidia/cublas/bin/cublas64_11.dll",
                "venv/Lib/site-packages/nvidia/cublas/bin/cublas64_12.dll",
                "venv/Lib/site-packages/nvidia/cublas/bin/cublas64_11.dll",
            ]
            cuda_loaded = False
            for path in cuda_paths:
                if Path(path).exists():
                    try:
                        import ctypes
                        ctypes.cdll.LoadLibrary(path)
                        logger.info(f"Załadowano CUDA z: {path}")
                        cuda_loaded = True
                        break
                    except Exception as e:
                        logger.warning(f"Nie udało się załadować {path}: {e}")
            if not cuda_loaded:
                logger.warning("Brak bibliotek CUDA — przełączam na CPU/int8")
                device = "cpu"
                compute_type = "int8"

        from faster_whisper import WhisperModel
        logger.info(f"Ładowanie modelu Whisper: {model_size} na {device} ({compute_type})")
        model = WhisperModel(model_size, device=device, compute_type=compute_type)
        logger.info("Model Whisper załadowany")
        return model

    except ImportError:
        logger.error("Brak biblioteki faster-whisper. Zainstaluj: pip install faster-whisper")
        return None
    except Exception as e:
        logger.error(f"Błąd ładowania modelu Whisper: {e}")
        return None


def transcribe_audio(
    file_path: str,
    model_size: str = "large-v3",
    language: str = "pl",
    device: str = "cuda",
    compute_type: str = "float16",
    beam_size: int = 5,
    vad_filter: bool = True,
) -> Optional[Dict]:
    """
    Transkrybuje plik audio.

    Returns:
        Dict z kluczami: text, text_with_timestamps, duration_sec,
        processing_time_sec, model_used, language
        lub None przy błędzie.
    """
    try:
        start = time.time()
        model = load_whisper_model(model_size, device, compute_type)
        if model is None:
            return None

        segments, info = model.transcribe(
            file_path,
            language=language if language != "auto" else None,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )

        full_text = []
        timestamped = []
        for seg in segments:
            text = seg.text.strip()
            full_text.append(text)
            timestamped.append(f"[{seg.start:6.2f}s -> {seg.end:6.2f}s] {text}")

        return {
            "text": "\n".join(full_text),
            "text_with_timestamps": "\n".join(timestamped),
            "duration_sec": info.duration,
            "processing_time_sec": time.time() - start,
            "model_used": model_size,
            "language": info.language,
        }

    except Exception as e:
        logger.error(f"Błąd transkrypcji: {e}")
        return None
