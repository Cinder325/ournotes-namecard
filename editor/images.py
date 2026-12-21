"""Local image persistence shared by placement and card navigation."""
from pathlib import Path
import cv2
import numpy as np
import time


def save(path, frame):
    path = Path(path)
    ok, encoded = cv2.imencode('.png', frame)
    if not ok:
        raise ValueError('Cannot encode the local evidence image')
    path.write_bytes(encoded.tobytes())


def stable_frame(device):
    """Wait for the inventory strip; shared scanner behaviour, no UI inputs."""
    time.sleep(.5)
    previous=None;stable=0;deadline=time.monotonic()+8
    while True:
        frame=device.screenshot()
        small=cv2.resize(frame[460:704],(640,122)).astype(np.float32)
        stable=stable+1 if previous is not None and np.mean(np.abs(small-previous))<.35 else 0
        if stable>=2 or time.monotonic()>=deadline:return frame,stable>=2
        previous=small;time.sleep(.2)
