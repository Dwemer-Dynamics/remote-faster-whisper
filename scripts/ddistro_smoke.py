"""Smoke test for ddistro_component: the server imports and Whisper transcribes on the installed device.

GPU variants run the tiny model on CUDA, which fails if ctranslate2 cannot load the CUDA libraries.
"""
import os
import sys
import sysconfig

# ctranslate2 loads cuDNN 9 and cuBLAS 12 by name, so put this venv's copies on the loader path (as start.sh
# does) and run again, since the loader only reads LD_LIBRARY_PATH when the process starts.
if os.environ.get("DDISTRO_COMPONENT_VARIANT") != "cpu" and not os.environ.get("_DDISTRO_CUDA_LIBS"):
    nvidia = os.path.join(sysconfig.get_paths()["purelib"], "nvidia")
    paths = [os.path.join(nvidia, "cudnn", "lib"), os.path.join(nvidia, "cublas", "lib"), os.environ.get("LD_LIBRARY_PATH", "")]
    os.environ["LD_LIBRARY_PATH"] = ":".join(p for p in paths if p)
    os.environ["_DDISTRO_CUDA_LIBS"] = "1"
    os.execv(sys.executable, [sys.executable, *sys.argv])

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
