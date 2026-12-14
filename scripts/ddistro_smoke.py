"""Smoke test for ddistro_component: the server imports and Whisper transcribes on the installed device.

GPU variants run the tiny model on CUDA, which fails if ctranslate2 cannot load the CUDA libraries.
"""
import os

import configargparse  # noqa: F401
import flask  # noqa: F401
import numpy as np
import soundfile  # noqa: F401
import speech_recognition  # noqa: F401
import yaml  # noqa: F401
from faster_whisper import WhisperModel

device = "cpu" if os.environ.get("DDISTRO_COMPONENT_VARIANT") == "cpu" else "cuda"
model = WhisperModel("tiny", device=device, compute_type="int8" if device == "cpu" else "float16",
                     download_root="models/")
segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="en")
list(segments)
print(f"Whisper transcribes on {device}.")
