#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""The NASA demo of the face recognition on the AppKit-E8, played over SDS.

    python demo/nasa_demo.py fetch    # the five NASA stills -> demo/media/ (make does it too)
    python demo/nasa_demo.py make     # -> recordings/nasa-demo/CameraIn.0.sds and demo.json
    python demo/nasa_demo.py run      # plays it on the board, presses the joystick on cue
    python demo/nasa_demo.py check    # who the board saw: recordings/nasa-demo/Detections.0.p.sds

The board learns two Artemis II astronauts from official NASA portraits and
then recognises them in close-ups from the crew's post-flight news
conference, while two other crew members stay unknown. demo/nasa-demo.json
holds the plan:

    still (10 fps)                   cue, 1.5 s into the still
    Koch, portrait           5 s     joystick centre: enrol PERSON 1
    Koch, second portrait    4 s     joystick right: add samples to PERSON 1
    Wiseman, portrait        3 s     -   (not learned)
    Glover, portrait         5 s     joystick centre: enrol PERSON 2
    Glover, second shot      4 s     joystick right: add samples to PERSON 2
    news conference (25 fps) 48 s    Koch, Wiseman, Glover, Hansen close-ups

fetch downloads the stills from images.nasa.gov. make cuts each still to its
crop square, scales it to the 416x416 RGB888 model input and holds it for its
seconds, with 1.2 s of black between stills so that the tracker ends a track
at each cut. It then decodes the four clip segments straight from NASA's
server (ffmpeg reads only what it needs of the 1 GB file, with HTTP range
requests) and joins them with 0.6 s of black. The record timeslots run on across the
whole stream, so the board's playback keeps the clip's pace. demo.json holds
the cues: when, after the start of the playback, which joystick press.

run starts SDSIO-Server (ARM::SDS pack utilities) on the board's MCU USB
(J2), waits for the firmware's SDSIO-Client, empties the gallery (user flag 6,
key G), starts the playback (key P) and, timed from the server's
"Playback: CameraIn" line, sets the flag a cue names: flag 1 (key B) is the
joystick's centre, flag 2 (key C) its right. The firmware takes each set flag
as one press and clears it. Stop the SDS view's SDSIO-Server first: one
server owns the USB client. If the server sees no client, reset the board
while it waits. The firmware restarts its USB client by itself when a server
goes away, so takes need no reset in between. When the stream ends the board
goes back to the live camera. --panel also records what the panel shows
(flag 0): demo/panel_to_video.py makes an MP4 of it.

run needs a POSIX host (it drives SDSIO-Server through a pseudo terminal).
On Windows, play the "NASA demo" step of demo/nasa-demo.sdsio.yml in the SDS
view and press B and C at the cue times that make prints.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PLAN = HERE / "nasa-demo.json"
MEDIA = HERE / "media"
OUT = ROOT / "recordings" / "nasa-demo"

SIZE = 416            # the detector's input: 416x416 RGB888
HEADER = struct.Struct("<II")  # SDS record header: timeslot (ms), data size
STILL_FPS = 10.0
CUE_AT = 1.5          # s into a still
# Black between two stills, longer than the tracker keeps a face it no longer
# sees (TRACKER_MAX_MISSES of cmsis-u85/src/tracker.c, 10 frames): without it a
# face of the next still in about the same place would carry on the last one's
# track, and its name.
GAP = 1.2
CUT = 0.6             # s of black between two segments of the clip
KEYS = {"enrol": "B", "add": "C", "clear": "G", "panel": "A"}  # SDSIO-Server keys of the user flags
RESET_HINT = "\n[demo] SDSIO-Server stopped: press RESET on the board, then run the demo again."
MAX_FACES = 16        # faces per Detections record (TRACKER_MAX_TRACKS)
FACE = struct.Struct("<iff")  # person (-1: unknown), score, similarity


def sds_utilities() -> Path:
    """The utilities folder of the newest installed ARM::SDS pack."""
    if os.environ.get("CMSIS_PACK_ROOT"):
        root = Path(os.environ["CMSIS_PACK_ROOT"])
    elif sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA", "")) / "Arm" / "Packs"
    else:
        root = Path.home() / ".cache" / "arm" / "packs"
    found = sorted(root.glob("ARM/SDS/*/utilities/sdsio-server.py"),
                   key=lambda p: [int(x) if x.isdigit() else x for x in p.parts[-3].replace("-", ".").split(".")])
    if not found:
        sys.exit(f"no ARM::SDS pack with utilities under {root}: build the AppKit-E8 target once, or set CMSIS_PACK_ROOT")
    return found[-1].parent


def still_path(still: dict) -> Path:
    return MEDIA / f"{still['nasa_id']}.jpg"


def cmd_fetch(plan: dict) -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    for s in plan["stills"]:
        path = still_path(s)
        if path.exists():
            print(f"{path.relative_to(ROOT)}: present")
            continue
        print(f"{s['url']}\n  -> {path.relative_to(ROOT)}")
        with urllib.request.urlopen(s["url"], timeout=60) as r:
            data = r.read()
        path.write_bytes(data)
    print("The clip is read from NASA's server by make; --video <file> uses a local copy instead.")


def square(bgr: np.ndarray, crop: list[int]) -> np.ndarray:
    """The crop square [x, y, side] of a BGR picture (black outside it) as 416x416 RGB."""
    import cv2

    x, y, side = crop
    pad = cv2.copyMakeBorder(bgr, side, side, side, side, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cut = pad[y + side : y + 2 * side, x + side : x + 2 * side]
    interpolation = cv2.INTER_AREA if side > SIZE else cv2.INTER_LINEAR
    return cv2.cvtColor(cv2.resize(cut, (SIZE, SIZE), interpolation=interpolation), cv2.COLOR_BGR2RGB)


def frames(video: str, start: float, length: float, fps: float):
    """BGR frames of the video (a file or a URL) from start, length s, at fps, decoded by ffmpeg."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", video], capture_output=True, text=True, check=True)
    w, h = (int(v) for v in probe.stdout.strip().split(",")[:2])
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{start}", "-t", f"{length}", "-i", video,
                             "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        data = proc.stdout.read(n)
        if len(data) < n:
            break
        yield np.frombuffer(data, np.uint8).reshape(h, w, 3)
    proc.wait()
    if proc.returncode:
        sys.exit(f"ffmpeg failed on {video} at {start} s")


def cmd_make(plan: dict, out: Path, video: str | None) -> None:
    import cv2

    if not all(still_path(s).exists() for s in plan["stills"]):
        cmd_fetch(plan)
    out.mkdir(parents=True, exist_ok=True)
    clip = plan["clip"]
    video = video or clip["url"]
    cues = []
    t = 0.0
    records = 0
    black = np.zeros((SIZE, SIZE, 3), np.uint8)

    def write(dst, rgb: np.ndarray, at: float) -> None:
        nonlocal records
        data = np.ascontiguousarray(rgb).tobytes()
        dst.write(HEADER.pack(round(at * 1000), len(data)))
        dst.write(data)
        records += 1

    with open(out / "CameraIn.0.sds", "wb") as dst:
        for n, s in enumerate(plan["stills"]):
            if n:
                for k in range(round(GAP * STILL_FPS)):
                    write(dst, black, t + k / STILL_FPS)
                t += GAP
            bgr = cv2.imread(str(still_path(s)))
            if bgr is None:
                sys.exit(f"{still_path(s)}: not a picture, delete it and run make again")
            rgb = square(bgr, s["crop"])
            if s.get("cue"):
                cues.append({"at": round(t + CUE_AT, 3), "press": s["cue"], "still": s["nasa_id"],
                             "person": s.get("person")})
            for k in range(round(s["seconds"] * STILL_FPS)):
                write(dst, rgb, t + k / STILL_FPS)
            t += s["seconds"]
        clip_start = t
        for n, (seg_start, seg_length) in enumerate(clip["segments"]):
            if n:
                for k in range(round(CUT * clip["fps"])):
                    write(dst, black, t + k / clip["fps"])
                t += round(CUT * clip["fps"]) / clip["fps"]
            print(f"clip segment {n + 1}/{len(clip['segments'])}: {seg_length} s from {seg_start} s", flush=True)
            count = 0
            for k, bgr in enumerate(frames(video, seg_start, seg_length, clip["fps"])):
                write(dst, square(bgr, clip["crop"]), t + k / clip["fps"])
                count += 1
            t += count / clip["fps"]
    (out / "demo.json").write_text(json.dumps(
        {"source": "demo/nasa_demo.py make", "clip_start": clip_start, "length": t, "cues": cues}, indent=2) + "\n")
    print(f"{out / 'CameraIn.0.sds'}: {records} records, {t:.1f} s ({clip_start:.0f} s stills, then the clip)")
    for c in cues:
        print(f"  {c['at']:5.1f} s  {c['press']:5s} {c['person'] or ''}  (key {KEYS[c['press']]})")


def cmd_run(out: Path, connect_timeout: float, panel: bool) -> int:
    import pty
    import select

    cues = json.loads((out / "demo.json").read_text())
    master, slave = pty.openpty()
    server = subprocess.Popen(
        [sys.executable, str(sds_utilities() / "sdsio-server.py"), "usb", "--workdir", str(out), "--no-progress-info"],
        stdin=slave, stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    output: list[str] = []

    def pump(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end and server.poll() is None:
            ready, _, _ = select.select([master], [], [], min(0.05, max(0.0, end - time.monotonic())))
            if ready:
                try:
                    data = os.read(master, 4096)
                except OSError:
                    return
                text = data.decode(errors="replace")
                output.append(text)
                sys.stdout.write(text)
                sys.stdout.flush()

    def key(k: str, why: str) -> None:
        os.write(master, k.encode())
        print(f"\n[demo] key {k}: {why}", flush=True)

    try:
        deadline = time.monotonic() + connect_timeout
        while server.poll() is None and "sdsFlags" not in "".join(output):
            if time.monotonic() > deadline:
                print(f"\n[demo] no SDSIO-Client within {connect_timeout:.0f} s: reset the board while the server runs",
                      file=sys.stderr)
                return 1
            pump(0.5)
        # A board left from an interrupted session restarts its USB client when
        # it finds the link out of step: the server sees it leave and come back.
        # Go on once the flags are exchanged after the last such restart.
        pump(3.0)
        while server.poll() is None:
            text = "".join(output)
            if text.rfind("sdsFlags") > text.rfind("disconnected"):
                break
            if time.monotonic() > deadline:
                print(f"\n[demo] the SDSIO-Client did not come back within {connect_timeout:.0f} s", file=sys.stderr)
                return 1
            pump(0.5)
        pump(1.0)
        if server.poll() is not None:
            print(RESET_HINT, file=sys.stderr)
            return 1
        key(KEYS["clear"], "empty the gallery")
        pump(1.0)
        if panel:
            key(KEYS["panel"], "record the panel as shown (flag 0): Panel.0.p.sds, demo/panel_to_video.py")
            pump(0.5)
        key("P", "start the playback")
        while "Playback: CameraIn" not in "".join(output):
            if server.poll() is not None:
                print(RESET_HINT, file=sys.stderr)
                return 1
            pump(0.05)
        t0 = time.monotonic()
        for c in cues["cues"]:
            pump(max(0.0, t0 + c["at"] - time.monotonic()))
            if server.poll() is not None:
                print(RESET_HINT, file=sys.stderr)
                return 1
            key(KEYS[c["press"]], f"{c['press']} {c.get('person') or ''} at {c['at']:.1f} s")
        while server.poll() is None and "Closed:   Detections" not in "".join(output):
            if time.monotonic() - t0 > cues["length"] + 60.0:
                print("\n[demo] the playback did not end", file=sys.stderr)
                break
            pump(1.0)
        pump(2.0)
        key("X", "end the server")
        pump(3.0)
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(5)
            except subprocess.TimeoutExpired:
                server.kill()
    return 0


def detections(path: Path):
    """(timeslot in ms, [(person, score, similarity), ...]) of each Detections record."""
    data = path.read_bytes()
    offset = 0
    while offset + HEADER.size <= len(data):
        timeslot, size = HEADER.unpack_from(data, offset)
        offset += HEADER.size
        faces = [FACE.unpack_from(data, offset + FACE.size * k) for k in range(min(MAX_FACES, size // FACE.size))]
        yield timeslot, [f for f in faces if f[1] > 0.0]
        offset += size


def cmd_check(plan: dict, out: Path) -> None:
    """When people were first named, and who the faces of each clip segment were."""
    cues = json.loads((out / "demo.json").read_text())
    clip = plan["clip"]
    # The segments' start times in the stream, from make's layout.
    starts, t = [], cues["clip_start"]
    for n, (_, length) in enumerate(clip["segments"]):
        if n:
            t += round(CUT * clip["fps"]) / clip["fps"]
        starts.append(t)
        t += length
    named: list[dict[int, int]] = [{} for _ in starts]
    known: set[int] = set()
    for ts, faces in detections(out / "Detections.0.p.sds"):
        for person, _score, _sim in faces:
            if person >= 0 and person not in known:
                known.add(person)
                print(f"{ts / 1000:6.1f} s  PERSON {person + 1} first named")
        seg = max((i for i, s in enumerate(starts) if ts >= s * 1000), default=-1)
        for person, _score, _sim in faces if seg >= 0 else []:
            named[seg][person] = named[seg].get(person, 0) + 1
    for i, counts in enumerate(named):
        who = clip.get("segment_people", [""] * len(starts))[i]
        print(f"clip segment {i + 1} ({who}): {sum(counts.values())} faces, " + ", ".join(
            f"{'unknown' if p < 0 else f'PERSON {p + 1}'} {n}" for p, n in sorted(counts.items())))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["fetch", "make", "run", "check"])
    ap.add_argument("--out", type=Path, default=OUT, help=f"the stream's folder (default {OUT.relative_to(ROOT)})")
    ap.add_argument("--video", help="make: a local copy of the news conference video instead of NASA's URL")
    ap.add_argument("--connect-timeout", type=float, default=120.0)
    ap.add_argument("--panel", action="store_true", help="run: record the panel as well (user flag 0)")
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text())
    if args.mode == "fetch":
        cmd_fetch(plan)
    elif args.mode == "make":
        cmd_make(plan, args.out, args.video)
    elif args.mode == "run":
        return cmd_run(args.out, args.connect_timeout, args.panel)
    else:
        cmd_check(plan, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
