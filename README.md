# ExecuTorch Face Recognition on the Arm Ethos-U85

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![ExecuTorch: 1.6.0](https://img.shields.io/badge/ExecuTorch-1.6.0-blue.svg)](https://www.keil.arm.com/packs/executorch-pytorch/)
[![CMSIS-Toolbox: 2.16](https://img.shields.io/badge/CMSIS--Toolbox-2.16-blue.svg)](https://open-cmsis-pack.github.io/cmsis-toolbox/)

<img src="images/panel-nasa-demo.png" alt="The AppKit-E8 panel during the NASA demo: an astronaut recognized as PERSON 1" width="260" align="left">

This example is a live face recognition application that runs on the [Alif
AppKit-E8](https://www.keil.arm.com/boards/alif-semiconductor-appkit-e8-aiml-a-b437af7). It uses the camera on the board to detect and
recognise faces, and shows each face with a box, a name and a similarity score on the display. The recognition test also runs on the Corstone-320 FVP simulation model using fixed test images.

This example shows how an AI coding agent can use the
[CMSIS Developer Assistant (CDA)](https://marketplace.visualstudio.com/items?itemName=Arm.cmsis-developer-assistant)
to develop and test an embedded ML application.

The project started from the [Arm ExecuTorch template](https://github.com/Arm-Examples/ExecuTorch-template).
It combines a custom-trained face detector, pretrained MobileFaceNet weights
and a camera and display pipeline adapted from the
[Traffic Counter example](https://github.com/Arm-Examples/CMSIS-Executorch-Traffic-Counter).

[See the three prompts that illustrate the development workflow](#developing-the-application-with-cda).

You may also use CDA prompts to document and explain how
the application works. [Read the application architecture and its prompts](doc/app-structure.md).

[**Watch this video to learn more...**](https://armkeil.blob.core.windows.net/developer/Files/videos/KeilStudio/The-Future-of-Software-Tooling.mp4)

<br clear="left"/>

The template's model conversion flow quantizes and deploys two PyTorch models.

- **YOLO26n** implements the detector that finds faces and five landmarks per face. [Ultralytics YOLO26 overview](https://docs.ultralytics.com/models/yolo26/)
- **MobileFaceNet** converts each aligned face into a 128-value embedding.
  This example uses the PyTorch implementation and its pretrained weights.
  [Original MobileFaceNets paper](https://arxiv.org/abs/1804.07573) ·
  [PyTorch implementation and weights](https://github.com/foamliu/MobileFaceNet)

Learn more in the [**Webinar 7, “Deploy PyTorch models on microcontrollers with
ExecuTorch”**](https://www.arm.com/resources/webinar/keil-studio).

## Quick Start

1. Install these extensions in VS Code.

   - [Arm Keil Studio Pack](https://marketplace.visualstudio.com/items?itemName=Arm.keil-studio-pack) and activate the free Keil MDK Community license.
   - [CMSIS Developer Assistant](https://marketplace.visualstudio.com/items?itemName=Arm.cmsis-developer-assistant)
   - [Arm CMSIS SDS](https://marketplace.visualstudio.com/items?itemName=Arm.cmsis-sds)

   To run on the AppKit-E8, also install [Alif SETOOLS](https://alifsemi.com/support/software-tools/ensemble/).

2. Clone this repository and open its root folder in VS Code. Once the project
   loads, wait for the required tools and software packs to finish installing.

   The repository includes the prebuilt, quantized models in the generated
   ExecuTorch AI layer. Both targets use this layer as shipped.

3. Choose a target in **CMSIS View - Manage Solution**, then follow its run instructions.

   | Target | What you can run |
   |---|---|
   | [AppKit-E8](#run-on-the-appkit-e8) | Live recognition on the board with its camera, panel and joystick |
   | [SSE-320-U85](#run-the-recognition-test-on-the-fvp) | Recognition test on the Corstone-320 FVP simulation model (requires no hardware) |

## Run the recognition test on the FVP

On macOS, run the FVP in Docker. See [FVPs on Mac](https://github.com/Arm-Examples/FVPs-on-Mac).

1. In **Manage Solution**, select **SSE-320-U85** and click **Apply**.
2. Click **Run**.

The test image has two photos of one astronaut and one photo of a different
astronaut. The first frame enrols the largest face as PERSON 1. The test
passes when the last frame shows PERSON 1 in the two correct photos only:

```text
frame 3: 3 faces, 2 known, 3 embedded; detect 4539 us (NPU 420 us), embed NPU 372 us
  PERSON 1    similarity 1.00  score 0.84  x1 75 y1 58 x2 157 y2 172
  PERSON 1    similarity 0.62  score 0.84  x1 292 y1 69 x2 359 y2 163
  ?           similarity 0.03  score 0.84  x1 174 y1 277 x2 242 y2 368
Test_result: PASS
```

The FVP verifies functional behavior. Its simulation model is not timing
accurate, so use measurements from the AppKit-E8 to assess performance.

## Run on the AppKit-E8

### Alif AppKit-E8 board

The application runs on the high-performance Cortex-M55 core (M55_HP) and
uses the Ethos-U85 for inference. Before the first run, use Alif SETOOLS to
program the Application Table of Contents (ATOC) and install the debug
stubs in MRAM. This lets the Secure Enclave boot the M55_HP core and
allows J-Link to load and debug the application. [Alif Ensemble E8 AppKit](https://alifsemi.com/support/kits/ensemble-e8appkit/) ·
[Alif Ensemble DFP/BSP setup](https://www.keil.arm.com/packs/ensemble-alifsemiconductor/overview/)

Install [Alif SETOOLS](https://alifsemi.com/support/software-tools/ensemble/)
and [SEGGER J-Link](https://www.segger.com/downloads/jlink/) V8.42 or later
on the host.

Connect and configure the board as follows.

| Board connection or switch | Setup |
|---|---|
| **PRG USB** | Connect to the host computer for power and J-Link debugging. |
| **MCU USB (J2)** | Connect to the host computer with a USB data cable for SDS recording and playback. |
| **Camera and display** | Attach the OV5675 camera and MIPI DSI panel. |
| **SW4** | Set to `SEUART` for SETOOLS communication and leave it in that position. |

#### Install the debug stubs

1. In the VS Code Command Palette, run **Preferences: Open User Settings
   (JSON)**. Add `"alif.setools.root"` with the full path to your Alif
   SETOOLS installation directory.

   For example, if you installed SETOOLS in `C:\Alif\SETOOLS`, add this
   entry:

   ```jsonc
   {
       "alif.setools.root": "C:/Alif/SETOOLS",
      :
   }
   ```

2. In VS Code, choose **Terminal → Run Task** and select
   **Alif: Install M55_HP debug stubs (AppKit-E8, single core configuration)**.
   If `app-write-mram` gets no response, press the board's reset button.

Repeat this task if another project reprograms the ATOC.

### Build and run

1. In **Manage Solution**, select **AppKit-E8** and click **Apply**.
2. Click **Run**. The load takes approximately 30 s.

| Joystick | Action |
|---|---|
| **Centre** | Enrol the largest face as a new person (maximum eight) |
| **Up / Down** | Select a person |
| **Right** | Add samples of the largest face to the selected person |
| **Left, 1 s** | Delete the selected person |

A known face has a coloured box with a name. An unknown face has a grey box
with `?`. The match threshold is 0.40 (`RECOGNIZER_MATCH` in
`cmsis-u85/src/recognizer.h`). The gallery is in RAM. A reset erases it.

### Debugger variables

- `console_log`: The log. It shows the step times every 100 frames.
  `tools/console_log.py` reads it from a shell.
- `face_status`: The counters, the step times and the faces of the last frame.
- `face_gallery`: The enrolled persons. Write a `name` to show it on the panel.
- `face_command`: 1 enrols, 2 adds samples, 3 deletes the selected person,
  4 deletes all persons.

## Troubleshooting

| Problem | Remedy |
|---|---|
| A face stays unknown | Enrol a large, frontal face in good light. Add samples in the light of the demo. |
| No frames, or `SRAM1: power request failed` | Disconnect PRG USB for 40 s. Do the load again. |
| SDSIO-Server finds no USB device | Start the server, then reset the board. Use a data cable on J2. |
| Error 35 after a debugger reset | No action is necessary. The application recovers. |

## Optional workflows

### Python setup for SDS, the NASA demo and model conversion

Install the VS Code Python extension if you plan to use the Python tools from
VS Code. Use [uv](https://docs.astral.sh/uv/) or Python 3.10 to 3.13 with pip.

```bash
./model_conversion/setup_venv.sh --uv --python 3.13
```

On Windows, use `model_conversion\setup_venv.bat`.

### Record and play back with SDS

SDS recordings contain images of people and their recognition results.
Get permission from everyone you record. [Privacy](#privacy)

1. Connect J2. The board shows as `SDSIO-Client`.
2. Install the SDSIO-Server packages (one time):

   ```bash
   uv pip install --python .venv/bin/python \
       -r ~/.cache/arm/packs/ARM/SDS/3.1.0/utilities/requirements.txt
   ```

3. In the SDS view of the
   [Arm CMSIS SDS extension](https://marketplace.visualstudio.com/items?itemName=Arm.cmsis-sds),
   select `sds/face.sdsio.yml`.
4. Start the server. Click **Record**, then click **Stop**.

The recordings go to `recordings/face/`:

- `CameraIn.<n>.sds`: The model input, 416x416 RGB888.
- `Detections.<n>.sds`: Person, score and similarity of each face.

**Playback** sends `CameraIn.0.sds` to the detector and records
`Detections.0.p.sds`. The stream formats are in `sds/*.sds.yml`.

### NASA demo

Install [ffmpeg](https://ffmpeg.org/) for this demo.

The board learns two astronauts from NASA photos. Then it recognizes them in
a NASA video with four astronauts. SDS user flags operate the joystick.

On Windows, run `make` and `check` with the virtual environment's
`.venv\Scripts\python.exe`. For playback between those steps, select
`demo/nasa-demo.sdsio.yml` in the SDS view and start playback. Press
**B** (enrol) and **C** (add) at the times reported by `make`.

On macOS and Linux, use the commands below. The VS Code tasks
**NASA demo: ...** also provide these three steps.

```bash
.venv/bin/python demo/nasa_demo.py make    # make recordings/nasa-demo/CameraIn.0.sds
.venv/bin/python demo/nasa_demo.py run     # send the stream to the board
.venv/bin/python demo/nasa_demo.py check   # show the result of each video segment
```

- `make` downloads the photos and the video segments. For a local copy of
  the video, use `--video <file>`.
- `run` starts SDSIO-Server. Stop all other SDSIO-Servers first. If the board
  does not connect, reset the board.
- `run --panel` also records the panel. `demo/panel_to_video.py` changes
  this recording into a video.

Result of `check`:

```text
clip segment 1 (astronaut A): 321 faces, PERSON 1 319, PERSON 2 2
clip segment 2 (astronaut C): 274 faces, unknown 274
clip segment 3 (astronaut B): 323 faces, unknown 11, PERSON 2 312
clip segment 4 (astronaut D): 275 faces, unknown 275
```

### Rebuild the models

```bash
uv pip install --python .venv/bin/python ultralytics==8.4.230 scikit-learn opencv-python
.venv/bin/python model/face/quantize_face.py        # model/face/FaceRecognition.pt2
.venv/bin/python model/face/eval_faces.py --int8    # LFW accuracy
cbuild setup cmsis-u85/cmsis-u85.csolution.yml --active AppKit-E8 --packs
.venv/bin/python model_conversion/create_ai_layer.py cmsis-u85/cmsis-u85.cbuild-mlops.yml
```

The scripts download their data into `model/face/.cache/`. In VS Code, the
task **Create AI layer** does the last two steps.

The models use int8 input. The firmware changes RGB888 to int8 during the
input copy (`arm_ethos_io_memcpy` in `cmsis-u85/src/detector.cpp`).

## Performance and accuracy

### AppKit-E8 performance

The board uses a Cortex-M55 at 400 MHz and an Ethos-U85-256.

| Metric | Result |
|---|---|
| Detector latency per frame | 20.7 ms for the full detection step, including 15.2 ms on the NPU |
| Embedder NPU latency | 3.8 ms per face embedded |
| Observed application throughput | 39 fps* |
| ExecuTorch program size in MRAM | 2.97 MB (int8) |

\* The application processed 39 frames per second on the AppKit-E8 with the
optimized camera and display pipeline. Throughput counts completed processing
loop iterations per second. The face count and enrolment settings were not
recorded for this measurement.

### Face verification accuracy

On the 6,000 LFW face pairs, the float model scored **97.3%** and the int8
model scored **97.9%**.

## Repository layout

| Path | Contents |
|---|---|
| `cmsis-u85/src/` | The application |
| `cmsis-u85/ai_layer/` | The generated ExecuTorch program |
| `cmsis-u85/board/` | The AppKit-E8 and Corstone-320 board layers |
| `model/face/` | The networks, weights, quantization, evaluation and training |
| `model_conversion/` | The AI layer generator of the template |
| `demo/` | The NASA demo |
| `sds/` | The SDS stream formats and configuration |
| `tools/` | `console_log.py` |

## Developing the application with CDA

The three prompts outline the [webinar](https://www.arm.com/resources/webinar/keil-studio)
workflow. In the recorded walkthrough, the agent ran Prompt 1 from the template
with the model assets below and passed the recognition test on the Corstone-320 FVP.
Prompts 2 and 3 describe the subsequent AppKit-E8 and SDS stages.

The published application also draws on earlier model development and hardware
optimization, including the camera and display pipeline from the
[Traffic Counter example](https://github.com/Arm-Examples/CMSIS-Executorch-Traffic-Counter).
Running the prompts from a clean template can produce a different implementation.

**To run the published application**, follow [Quick Start](#quick-start).
This repository includes the prebuilt quantized AI layer for both targets.

### Starting material

**To follow Prompt 1**, start with the
[Arm ExecuTorch template](https://github.com/Arm-Examples/ExecuTorch-template).
Create `model/face/` in the template and place these three files there before
running the prompt.

| File | Description |
|---|---|
| [`yolo26n-noattn-face.yaml`](model/face/yolo26n-noattn-face.yaml) | YOLO26n-Pose detector architecture |
| [`yolo26n-noattn-faces.pt`](model/face/yolo26n-noattn-faces.pt) | Detector weights trained on WIDER FACE with five facial landmarks |
| [`mobilefacenet.pt`](https://github.com/foamliu/MobileFaceNet/releases/tag/v1.0) | Pretrained MobileFaceNet weights from the v1.0 release |

The detector omits the attention blocks and the stride-32 output to simplify
deployment on the Ethos-U85. A different YOLO26n checkpoint can change
accuracy, model size and runtime performance.

### Webinar prompts

**Prompt 1: from the template to two networks on the FVP**

```text
This is the Arm ExecuTorch template. Turn its cmsis-u85 solution
into a face recognition application: a YOLO26n detector that
finds faces with five landmarks, and MobileFaceNet that turns
each face, aligned by its landmarks, into an embedding to tell
people apart. The trained weights of both are in model/. Both run
on the Ethos-U85 as two methods of one ExecuTorch program,
exported through the csolution's mlops flow. Check the
recognition on LFW in float and in int8. Then show detection,
tracking and recognition of a test image with three faces on the
Corstone-320 FVP. Size it for the Alif AppKit-E8, which is where
it goes next.
```

**Prompt 2: onto the AppKit-E8**

```text
The Alif AppKit-E8 is connected. Add it as a target and bring the
face recognition onto it: the OV5675 camera through the ISP, the
camera picture on the panel with a box, the name and the
similarity around every face, and the joystick to enrol up to
eight people. Measure the NPU time of both networks and the frame
rate on the board.
```

**Prompt 3: SDS, recording and playback**

```text
Integrate SDS over the board's USB device (J2). Record the
detector's input and the results from the board, and play
recorded data or a video from this Mac back into the detector
instead of the camera. Show it by playing a video clip to the
board and enrolling a person during the playback.
```

### Lessons learned

A separate run from a clean template produced a working face recognition
application on both the FVP and the AppKit-E8. It used a different detector
checkpoint and camera and display pipeline. Tracking, memory use and
real-time performance also differed.

The original prompts ask the agent to measure the frame rate. A performance
target gives the agent a reason to profile the application and optimize it.
Similarly, specifying how long a name should remain stable and how enrolment
should work helps define what to test during video playback.

The following **proposed additions** have not yet been tested together from
a clean template.

**Prompt 1 — Recognition quality**

```text
Keep the name of a face stable over several frames,
and allow several enrolment samples per person.
```

**Prompt 2 — Real-time performance**

```text
Reach at least 30 fps with a recognized face. Profile
and optimize until that is reached, or identify and
measure the limiting processing steps.
```

**Prompt 3 — SDS integration**

```text
Use the standard SDSIO-Server and the Arm CMSIS SDS
extension for VS Code. Provide stream descriptions,
recording and playback configurations, enrolment via
SDS user flags and optional panel recording.
```

## Licences

The code is under the Apache License 2.0 ([LICENSE](LICENSE)). The ExecuTorch
sources are under BSD-3-Clause (`cmsis-u85/src/LICENSE-ExecuTorch`). The Alif
files of the AppKit-E8 board layer are under the Alif Semiconductor Software
License Agreement
([LICENSE-Alif.txt](cmsis-u85/board/AppKit-E8/LICENSE-Alif.txt)).

The photos and the video are NASA images. NASA does not endorse this example.
Refer to the [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/).

## Privacy

An embedding is biometric data. The board keeps it in RAM only. SDS
recordings contain photos of persons and recognition results. Record only
with the permission of these persons. The application has no liveness check.
Do not use it for access control.
