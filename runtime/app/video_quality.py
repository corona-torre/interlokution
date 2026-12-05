"""Sharper avatar video over WebRTC.

aiortc's VP8 encoder starts at 500 kbps and caps at 1.5 Mbps with a max quantizer of 56: fine for a
webcam over the internet, but it smears a close-up face (eyes, teeth) badly. Here everything is on
the local machine, so give it real bandwidth. Configurable with VIDEO_KBPS / VIDEO_MAX_KBPS.
"""

import os

import aiortc.codecs.h264 as _h264
import aiortc.codecs.vpx as _vpx

_START = int(os.environ.get("VIDEO_KBPS", "4000")) * 1000
_MAX = int(os.environ.get("VIDEO_MAX_KBPS", "8000")) * 1000

for _m in (_vpx, _h264):
    _m.DEFAULT_BITRATE = _START
    _m.MIN_BITRATE = min(_START, 1_500_000)
    _m.MAX_BITRATE = _MAX
