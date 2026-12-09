# ExecuTorch Face Recognition on the Arm Ethos-U85

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![ExecuTorch: 1.6.0](https://img.shields.io/badge/ExecuTorch-1.6.0-blue.svg)](https://www.keil.arm.com/packs/executorch-pytorch/)
[![CMSIS-Toolbox: 2.16](https://img.shields.io/badge/CMSIS--Toolbox-2.16-blue.svg)](https://open-cmsis-pack.github.io/cmsis-toolbox/)

This is the face recognition example from the ExecuTorch webinar. An Alif
Ensemble E8 AppKit recognizes the people its camera sees. Two neural
networks run entirely on the Ethos-U85-256 NPU, as two methods of one
ExecuTorch program:

- **Ultralytics YOLO26n**, trained on faces, finds every face in the 416x416
  frame together with five landmarks (eyes, nose, mouth corners).
- **MobileFaceNet** takes each face, aligned to 112x112 by its landmarks, and
  turns it into an embedding of 128 numbers.

The Cortex-M55 tracks the faces from frame to frame. It compares each
embedding with up to eight people that you enrol on the board with the
joystick. The panel shows the camera picture with a box, a name and a
similarity score around every face.

Over the board's USB device, the [Synchronous Data Stream (SDS)
framework](https://github.com/ARM-software/SDS-Framework) records the model
input and the results. It can also play recorded data back into the detector
in place of the camera. The [NASA demo](#5-the-nasa-demo-over-sds) uses this:
the board learns two Artemis II astronauts from official portraits, then
recognizes them in their post-flight news conference.

<img src="images/panel-nasa-demo.png" alt="The AppKit-E8 panel during the NASA demo: Christina Koch recognized as PERSON 1" width="300">

The application is built on the
[Arm ExecuTorch template](https://github.com/Arm-Examples/ExecuTorch-template)
(`cmsis-u85`). It uses the same model-conversion flow:
`model/face/quantize_face.py` quantizes both networks into one
`FaceRecognition.pt2`. The CMSIS-Toolbox `mlops:` node passes the target
settings to `model_conversion/create_ai_layer.py`, which lowers that file with
Vela into the AI layer.

| Measured on the AppKit-E8 (Cortex-M55 at 400 MHz, Ethos-U85-256) | |
|---|---|
| Detector, NPU time | 15.2 ms per 416x416 frame |
| Detector step (input copy, NPU, decode) | 20.7 ms |
| Embedder, NPU time | 3.8 ms per 112x112 face |
| Frame rate | 39 fps with the camera |
| Program in MRAM | 2.97 MB (both networks, int8) |
| Recognition on LFW (6000 pairs) | 97.3 % in float, 97.9 % in int8; no false accept at the threshold of 0.40 |
| NASA demo (1193 faces in 48 s of video) | Koch 319 of 321 frames named, Glover 312 of 323; the two people who were not enrolled are never named |

## Targets

The CMSIS solution `cmsis-u85/cmsis-u85.csolution.yml` has two target-types:

| Target-type | Hardware | What runs |
|---|---|---|
| **AppKit-E8** | [Alif Ensemble E8 AppKit](https://alifsemi.com/support/kits/ensemble-e8appkit/) (AppKit-E8-AIML), Cortex-M55 HP core with Ethos-U85-256 | The full application: OV5675 camera through the ISP, MIPI DSI panel, joystick, and SDS over USB |
| **SSE-320-U85** | Arm Corstone-320 FVP (Cortex-M85, Ethos-U85-256) | Detection, tracking and recognition on a built-in test image with three faces. The run ends with `Test_result: PASS`. No board needed. |

## Prerequisites

- [VS Code](https://code.visualstudio.com/) with the
  [Keil Studio Pack](https://marketplace.visualstudio.com/items?itemName=Arm.keil-studio-pack)
  (CMSIS Solution 1.70.0 or newer) and the
  [Python extension](https://marketplace.visualstudio.com/items?itemName=ms-python.python).
  When you open the folder, accept the tools that the Arm Tools Environment
  Manager offers from `vcpkg-configuration.json`: CMSIS-Toolbox, Arm Compiler
  6, CMake, Ninja and the Arm FVPs. The application builds with Arm Compiler 6.
  Keil Studio manages its license; the free Keil MDK Community edition is
  enough.
- [uv](https://docs.astral.sh/uv/getting-started/installation/), or Python
  `>=3.10,<3.14` with pip, for the Python environment.
- [ffmpeg](https://ffmpeg.org/), with `ffprobe`, on the `PATH`. Only the NASA
  demo needs it.
- macOS only: Arm ships no native FVP for macOS. Follow
  [FVPs on Mac](https://github.com/Arm-Examples/FVPs-on-Mac) to run the
  Corstone-320 FVP in Docker.
- AppKit-E8 only:
  - [SEGGER J-Link software](https://www.segger.com/downloads/jlink/) V8.42 or
    later, for the board's on-board J-Link.
  - [Alif SETOOLS](https://alifsemi.com/support/software-tools/ensemble/)
    (login required), once per board (see
    [Prepare the board once](#prepare-the-board-once)).

The packs install when the solution is first loaded: `PyTorch::ExecuTorch`
1.6.0, `ARM::CMSIS-Ethos-U`, `AlifSemiconductor::Ensemble` 2.2.1, `ARM::SDS`,
`Keil::MDK-Middleware` and `ARM::SSE_320_BSP`.

## 1. Get the project

```bash
git clone https://github.com/Arm-Examples/ExecuTorch-Face-Recognition.git
cd ExecuTorch-Face-Recognition
./model_conversion/setup_venv.sh --uv --python 3.13   # or without --uv, using pip
```

Open the folder in VS Code. On Windows use `model_conversion\setup_venv.bat`.
The script creates `.venv/` in the workspace root.

The AI layer `cmsis-u85/ai_layer/` and the quantized models
`model/face/FaceRecognition.pt2` are committed, so the application builds
without a model export. To reproduce or change the models, see
[Rebuild the models](#6-rebuild-the-models-optional).

## 2. Run on the Corstone-320 FVP

In the CMSIS view, open **Manage Solution**, select the target-type
**SSE-320-U85** and click **Apply**. Then click **Run**.

Instead of the camera, the application uses a test image with three NASA
portraits (Wikimedia Commons, public domain): one person in two different
photos, and somebody else. It runs four frames:

1. The first frame enrols the largest face as PERSON 1.
2. The run passes when the last frame names that person in both photos and
   not in the third.

```text
Face recognition: YOLO26n and MobileFaceNet on the Ethos-U85, input 416x416 RGB888, faces 112x112, core 25 MHz
PERSON 1: 1 SAMPLES
frame 0: 3 faces, 1 known, 3 embedded; detect 4542 us (NPU 422 us), embed NPU 350 us
  ?           similarity 0.00  score 0.84  x1 75 y1 58 x2 157 y2 172
  PERSON 1    similarity 0.62  score 0.84  x1 292 y1 69 x2 359 y2 163
  ?           similarity 0.03  score 0.84  x1 174 y1 277 x2 242 y2 368
...
frame 3: 3 faces, 2 known, 3 embedded; detect 4539 us (NPU 420 us), embed NPU 372 us
  PERSON 1    similarity 1.00  score 0.84  x1 75 y1 58 x2 157 y2 172
  PERSON 1    similarity 0.62  score 0.84  x1 292 y1 69 x2 359 y2 163
  ?           similarity 0.03  score 0.84  x1 174 y1 277 x2 242 y2 368
Test_result: PASS
```

The FVP simulates the NPU in fast functional mode, so its times are not those
of a board. To run from the command line, use a shell with the tools from
`vcpkg-configuration.json` on the `PATH`:

```bash
cbuild cmsis-u85/cmsis-u85.csolution.yml --active SSE-320-U85 --packs
FVP_Corstone_SSE-320 -f cmsis-u85/board/Corstone-320/fvp_config.txt --simlimit 600 \
    -a cmsis-u85/out/cmsis-u85/SSE-320-U85/Release/cmsis-u85.axf
```

## 3. Run on the AppKit-E8

### Board setup

- **PRG USB** to the host. It supplies power, the on-board J-Link and the
  Secure Enclave UART.
- **MCU USB (J2)** to the host with a data cable, for SDS. This connection is
  optional.
- The **OV5675 camera module** (it ships with the kit) on the MIPI camera
  connector, and the 480x800 **MIPI DSI panel**.
- **SW4** on `SEUART`. Leave it there: the application uses no UART. Its
  console is a log buffer in the DTCM that the debugger reads.

### Prepare the board once

The Secure Enclave boots the M55 HP core from a table of contents in MRAM.
That table must point at the HP core's MRAM region, at 0x80200000.

1. In your VS Code user settings, set `"alif.setools.root"` to the SETOOLS
   folder, the one that contains `app-gen-toc` and `app-write-mram`.
2. Run **Terminal > Run Task > Alif: Install M55_HP debug stubs (AppKit-E8,
   single core configuration)**. The first time, choose COM port discovery.
   If `app-write-mram` gets no answer, press the board's reset button while
   it waits.

A board that was already prepared for another application loading at
0x80200000 needs nothing new.

### Build, load and run

In **Manage Solution**, select **AppKit-E8**, click **Apply**, then **Run**
(or **Debug**). The J-Link programs the image into MRAM in about 30 s.

> [!NOTE]
> A **CMSIS Load** that ends after two or three seconds may have programmed
> nothing. If the board still runs the old firmware, load again.

After a few seconds the panel shows the camera picture, with a grey box
around every face.

| Joystick | Action |
|---|---|
| **Centre** | Enrol the largest face as a new person: ten embeddings from ten frames become `PERSON n` (up to eight people) |
| **Up / Down** | Move the `>` mark through the gallery |
| **Right** | Add ten more embeddings of the largest face to the selected person, for example another angle, or glasses on or off |
| **Left, held 1 s** | Delete the selected person |

An enrolled face gets a box in the person's colour, with the name and the
cosine similarity. A face that matches nobody keeps a grey box with `?` and
the similarity to the nearest person. A face counts as a person from a
similarity of 0.40 (`RECOGNIZER_MATCH` in `cmsis-u85/src/recognizer.h`),
decided over several frames. Faces smaller than 24 pixels are not embedded.
Below the picture, the panel shows the detector's face score per anchor for
the stride 8 and stride 16 outputs.

The gallery stays in RAM and a reset empties it.

### Inspect the application with the debugger

- **`console_log`**: the console. It holds the bring-up messages, every
  enrolment, and the timing of each step every 100 frames. Read it in the
  debugger's Watch view, or from a shell with
  `python tools/console_log.py cmsis-u85/out/cmsis-u85/AppKit-E8/Release/cmsis-u85.axf.map`
  (uses J-Link Commander).
- **`face_status`**: frame counters, the time of each step in microseconds,
  the camera state, and the faces of the last frame.
- **`face_gallery`**: the enrolled people. Write a `name` (11 characters) and
  the panel shows it.
- **`face_command`**: does what the joystick does. 1 enrols, 2 adds samples,
  3 deletes the selected person, 4 deletes everybody.

## 4. Record and play back with SDS

With the firmware running and J2 connected, the board enumerates as
`SDSIO-Client`. Both the SDS view of the
[Arm CMSIS SDS extension](https://marketplace.visualstudio.com/items?itemName=Arm.cmsis-sds)
and SDSIO-Server from the `ARM::SDS` pack can talk to it.

`sds/face.sdsio.yml` is the configuration for live recordings. Select it in
the SDS view, start the server, then click **Record** and **Stop**. The view
writes these files into `recordings/face/`:

- `CameraIn.<n>.sds`: the model input, 416x416 RGB888.
- `Detections.<n>.sds`: person, score and similarity of up to 16 faces per
  frame.

**Playback** sends `CameraIn.0.sds` back into the detector in place of the
camera, and records the board's results as `Detections.0.p.sds`. The stream
formats are in `sds/*.sds.yml`.

Install the Python packages of SDSIO-Server once into the workspace
environment:

```bash
uv pip install --python .venv/bin/python \
    -r ~/.cache/arm/packs/ARM/SDS/3.1.0/utilities/requirements.txt
```

On Windows, the packs are in `%LOCALAPPDATA%\Arm\Packs`. On a host without
uv, use `.venv/bin/python -m pip install -r ...`.

## 5. The NASA demo over SDS

`demo/nasa_demo.py` builds the stream of the webinar demo and plays it to
the board. The stream is 75.6 s long:

1. Five official NASA portraits of the Artemis II crew, each held for a few
   seconds at 10 fps.
2. 48 s of close-ups from the crew's post-flight news conference at 25 fps,
   in four segments: Koch, Wiseman, Glover, Hansen.

During the portraits, the script presses the joystick through SDS user
flags. It enrols Christina Koch as PERSON 1 and Victor Glover as PERSON 2.
In the video, the board recognizes both of them; Reid Wiseman and Jeremy
Hansen were never enrolled and stay unknown.

The script needs ffmpeg and the SDSIO-Server packages from
[section 4](#4-record-and-play-back-with-sds), which include OpenCV.

```bash
.venv/bin/python demo/nasa_demo.py make    # stills and video segments -> recordings/nasa-demo/CameraIn.0.sds
.venv/bin/python demo/nasa_demo.py run     # play it to the running board, press the joystick on cue
.venv/bin/python demo/nasa_demo.py check   # what the board named in each video segment
```

- **`make`**
  - Downloads the five stills from images.nasa.gov into `demo/media/`.
  - Decodes the four video segments directly from NASA's server. ffmpeg
    fetches only the parts it needs from the 1 GB file, using range requests.
  - Writes the stream and its cues (when to press which key) to
    `recordings/nasa-demo/`. The stream is byte-identical to the one played
    in the webinar.
  - To use a local copy of the video, add `--video <file>`.
- **`run`**
  - Starts SDSIO-Server in USB mode and waits for the board. If no client
    connects, reset the board while the script waits.
  - Empties the gallery (flag 6), starts the playback, and sets flag 1
    (joystick centre) and flag 2 (joystick right) at the cue times.
  - When the stream ends, the board goes back to the live camera.
  - Stop any SDSIO-Server of the SDS view first: only one server can own the
    USB client.
  - To also record what the panel shows, add `--panel`. Then turn that
    recording into a video with
    `python demo/panel_to_video.py recordings/nasa-demo/Panel.0.p.sds -o panel.mp4`.
- **`check`** prints, for example:

  ```text
     1.8 s  PERSON 1 first named
    17.4 s  PERSON 2 first named
  clip segment 1 (Koch): 321 faces, PERSON 1 319, PERSON 2 2
  clip segment 2 (Wiseman): 274 faces, unknown 274
  clip segment 3 (Glover): 323 faces, unknown 11, PERSON 2 312
  clip segment 4 (Hansen): 275 faces, unknown 275
  ```

`run` drives SDSIO-Server through a pseudo terminal, so it needs macOS or
Linux. On Windows, select `demo/nasa-demo.sdsio.yml` in the SDS view, play
its step, and press **B** (enrol) and **C** (add) at the cue times that
`make` prints. The same three steps are available as VS Code tasks
(**NASA demo: ...**).

The stills and the video are NASA media, credited to NASA. NASA's use does
not imply endorsement. See the
[NASA images and media usage guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/).

## 6. Rebuild the models (optional)

The committed `FaceRecognition.pt2` was made by the steps below. Each step
downloads its inputs on first use into `model/face/.cache/`, which is not
committed:

- the Ultralytics YOLO26n checkpoint,
- the MobileFaceNet weights (checked by SHA-256),
- COCO128 for calibration,
- LFW for the evaluation.

```bash
uv pip install --python .venv/bin/python ultralytics==8.4.230 scikit-learn opencv-python
.venv/bin/python model/face/quantize_face.py        # -> model/face/FaceRecognition.pt2
.venv/bin/python model/face/eval_faces.py --int8    # LFW accuracy, float and int8
cbuild setup cmsis-u85/cmsis-u85.csolution.yml --active AppKit-E8 --packs
.venv/bin/python model_conversion/create_ai_layer.py cmsis-u85/cmsis-u85.cbuild-mlops.yml
```

In VS Code, the last two steps are **Terminal > Run Task > Create AI layer**,
run after a build of the solution.

`quantize_face.py` makes the int8 quantization in PyTorch for the
Ethos-U85-256:

- Both programs take an int8 picture directly. Their first operator
  dequantizes the RGB bytes with scale 1/255 and zero point -128. The
  firmware turns each RGB888 byte into that int8 value with a Helium XOR
  while the Ethos-U backend copies the input
  (`arm_ethos_io_memcpy` in `cmsis-u85/src/detector.cpp`).
- Constant methods carry the input sizes. The firmware checks them against
  its own at start-up.

The detector's training (`model/face/train_faces.py`, on WIDER FACE) and the
test image of the FVP (`model/face/make_test_image.py`) are included for
reference.

## Repository layout

| Path | Contents |
|---|---|
| `cmsis-u85/cmsis-u85.csolution.yml` | The solution: the two target-types and the `mlops:` node |
| `cmsis-u85/src/` | The application. `app_face.cpp` is the frame loop and the panel. `detector.cpp` runs both networks with ExecuTorch. `recognizer.c` handles alignment and the gallery, `tracker.c` the tracks. Also camera, image, joystick and SDS (`rec_play.c`) |
| `cmsis-u85/ai_layer/` | Generated: the ExecuTorch program as a C array, and the operator selection |
| `cmsis-u85/board/AppKit-E8/` | The AppKit-E8 board layer: startup, memory map, panel, Ethos-U setup, Alif boot stubs, Vela configuration |
| `cmsis-u85/board/Corstone-320/` | The FVP board layer |
| `model/face/` | Both networks in PyTorch (`face.py`), the detector weights, quantization, evaluation, training, test image |
| `model_conversion/` | The template's AI-layer generator |
| `demo/` | The NASA demo: `nasa_demo.py`, its plan `nasa-demo.json`, its SDS configuration, `panel_to_video.py` |
| `sds/` | SDS stream metadata (`*.sds.yml`) and the configuration for live recordings |
| `tools/` | `console_log.py` |

## The webinar prompts

In the webinar, an AI coding agent in VS Code, working with the CMSIS
Developer Assistant, built this application from the ExecuTorch template.
The workspace started as a clone of the template, with the trained weights
of both networks in `model/`. The agent received three prompts, one after
another:

**Prompt 1: from the template to two networks on the FVP**

```text
This is the Arm ExecuTorch template. Turn its cmsis-u85 solution into a face recognition application: a YOLO26n detector that finds faces with five landmarks, and MobileFaceNet that turns each face, aligned by its landmarks, into an embedding to tell people apart. The trained weights of both are in model/. Both run on the Ethos-U85 as two methods of one ExecuTorch program, exported through the csolution's mlops flow. Check the recognition on LFW in float and in int8. Then show detection, tracking and recognition of a test image with three faces on the Corstone-320 FVP. Size it for the Alif AppKit-E8, which is where it goes next.
```

**Prompt 2: onto the AppKit-E8**

```text
The Alif AppKit-E8 is connected. Add it as a target and bring the face recognition onto it: the OV5675 camera through the ISP, the camera picture on the panel with a box, the name and the similarity around every face, and the joystick to enrol up to eight people. Measure the NPU time of both networks and the frame rate on the board.
```

**Prompt 3: SDS, recording and playback**

```text
Integrate SDS over the board's USB device (J2). Record the detector's input and the results from the board, and play recorded data or a video from this Mac back into the detector instead of the camera. Show it by playing a video clip to the board and enrolling a person during the playback.
```

## Troubleshooting

- **A face is found but stays unknown.** Enrol with the face frontal, well
  lit and large in the picture. Then add samples (joystick right) under the
  lighting you demonstrate in.
- **The log shows no frames, or `SRAM1: power request failed`.** The Secure
  Enclave has stopped answering. A reset does not help. Unplug PRG USB, wait
  about 40 s, and load again.
- **SDSIO-Server sees no USB device.** The client connects while the firmware
  starts. Start the server first, then reset the board. J2 needs a data
  cable connected directly to the host.
- **The first inference after a debugger reset reports error 35.** The NPU
  was still busy with a job from before the reset. The loop recovers by
  itself.

## Models, data and licences

The code in this repository is under the Apache License 2.0
([LICENSE](LICENSE)). `cmsis-u85/src/LICENSE-ExecuTorch` covers the
ExecuTorch sources (BSD-3-Clause). The two networks, and the data behind
them, have their own terms:

| Part | Origin | Terms |
|---|---|---|
| Detector architecture and training code | Ultralytics YOLO26. `model/face/yolo26n-noattn-face.yaml` is its pose model without the attention blocks and without the stride 32 output; it starts from `yolo26n.pt` | AGPL-3.0, or an Ultralytics Enterprise License |
| Detector weights `model/face/yolo26n-noattn-faces.pt`, and what is compiled from them (`FaceRecognition.pt2`, `cmsis-u85/ai_layer/`) | Trained by `model/face/train_faces.py` on the training images of [WIDER FACE](http://shuoyang1213.me/WIDERFACE/), with the five-landmark annotations of RetinaFace | Derived from Ultralytics weights (AGPL-3.0). WIDER FACE is for non-commercial research |
| Embedder architecture (`model/face/face.py`) | MobileFaceNet (Chen et al., arXiv 1804.07573), in the layout of [foamliu/MobileFaceNet](https://github.com/foamliu/MobileFaceNet) | Apache-2.0 |
| Embedder weights: downloaded at export from the foamliu/MobileFaceNet v1.0 release, compiled into `FaceRecognition.pt2` and the AI layer | Trained by that repository's author on the refined MS-Celeb-1M | The release is Apache-2.0. MS-Celeb-1M has been withdrawn by its publisher |
| Evaluation data | Labeled Faces in the Wild, downloaded by `eval_faces.py`, used only for the accuracy figures | Research data set; not in the repository |
| Calibration data | COCO128 | COCO annotations CC BY 4.0; the images carry their own Flickr licences |
| FVP test image (`cmsis-u85/src/test_image.c`) | NASA portraits from Wikimedia Commons | Public domain |
| NASA demo media | images.nasa.gov, downloaded by `demo/nasa_demo.py`, not in the repository except as the panel picture in `images/` | NASA media guidelines; no endorsement implied |

Because of these origins, the trained weights and the committed AI layer are
for research and demonstration only. A product needs a detector and an
embedder trained on data you have the rights to, and a licence for the
Ultralytics code or a different detector. The application around the two
networks does not change.

Ultralytics and YOLO are trademarks of Ultralytics Inc. This repository is
an independent example that uses Ultralytics software; it is not affiliated
with, sponsored by or endorsed by Ultralytics.

## Privacy

The embedding of an enrolled person is biometric data. In this example it
stays in the board's RAM: it is not written to MRAM, not transmitted, and is
lost at the next reset. A debugger attached to the board can read the
gallery.

SDS recordings are different. `CameraIn` holds the camera picture of
everybody in front of the board, `Panel` holds the same with names, and
`Detections` records who was recognized and when. Record only with the
consent of the people in the picture.

The recognition has no liveness check: a photo of an enrolled person is
recognized as that person. This is a demonstration of two networks on an
NPU, not an access control system.
