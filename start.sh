#!/bin/bash
cd /home/dwemer/remote-faster-whisper
source /home/dwemer/python-stt/bin/activate
# ctranslate2 loads cuDNN 9 and cuBLAS 12 by name; use the copies in this venv, not whatever the system has.
site_packages="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export LD_LIBRARY_PATH="$site_packages/nvidia/cudnn/lib:$site_packages/nvidia/cublas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 remote_faster_whisper.py  -c /home/dwemer/remote-faster-whisper/config.yaml &> log.txt&



