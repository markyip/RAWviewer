"""Start the packaged Linux app on a virtual screen and check that it shows a photo.

    python testplan/linux_package_check.py <app> <testplan/fixtures photo> <screenshot.png>

The photo is phone_portrait: blue sky above a grey wall. An app that starts but shows
an empty window fails.
"""
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

SKY, WALL = (150, 180, 220), (120, 125, 118)


def share_of(picture, colour, tolerance=22):
    return float((np.abs(picture.astype(int) - colour).max(axis=2) < tolerance).mean())


def main() -> int:
    app, photo, shot = sys.argv[1:4]
    log_path = os.path.splitext(shot)[0] + ".log"
    # The packaged app must not find this environment's Python or Qt.
    env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG") if k in os.environ}
    env.update(DISPLAY=":97", LIBGL_ALWAYS_SOFTWARE="1", QT_QPA_PLATFORM="xcb")
    screen = subprocess.Popen(["Xvfb", ":97", "-screen", "0", "1600x1000x24"], stderr=subprocess.DEVNULL)
    program = None
    try:
        time.sleep(2)
        with open(log_path, "wb") as log:
            program = subprocess.Popen([app, photo], env=env, stdout=log, stderr=log)
        sky = wall = 0.0
        for _ in range(30):
            time.sleep(3)
            if program.poll() is not None:
                break
            subprocess.run([shutil.which("import"), "-window", "root", shot], env=env, check=True)
            picture = np.asarray(Image.open(shot).convert("RGB"))
            sky, wall = share_of(picture, SKY), share_of(picture, WALL)
            if sky > 0.08 and wall > 0.15:
                print(f"PASS  the photo is on screen (sky {sky:.0%}, wall {wall:.0%})")
                return 0
        print(f"FAIL  exit code {program.poll()}, sky {sky:.0%}, wall {wall:.0%}")
        with open(log_path, errors="replace") as log:
            print(log.read()[-6000:])
        return 1
    finally:
        for process in (program, screen):
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(20)


if __name__ == "__main__":
    sys.exit(main())
