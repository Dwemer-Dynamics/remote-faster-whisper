#!/bin/bash
cd /home/dwemer/remote-faster-whisper
source /home/dwemer/python-stt/bin/activate
python3 remote_faster_whisper.py  -c /home/dwemer/remote-faster-whisper/config.yaml &> log.txt&



