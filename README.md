# ExecuTorch Face Recognition on the Arm Ethos-U85

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)
[![ExecuTorch: 1.6.0](https://img.shields.io/badge/ExecuTorch-1.6.0-blue.svg)](https://www.keil.arm.com/packs/executorch-pytorch/)
[![CMSIS-Toolbox: 2.16](https://img.shields.io/badge/CMSIS--Toolbox-2.16-blue.svg)](https://open-cmsis-pack.github.io/cmsis-toolbox/)

This is the face recognition example from the ExecuTorch webinar. The Alif
Ensemble E8 AppKit recognizes the persons in front of its camera. Two
networks run on the Ethos-U85-256 NPU, as two methods of one ExecuTorch
program:

- **YOLO26n** (Ultralytics) finds the faces and five landmarks per face.
- **MobileFaceNet** changes each aligned face into an embedding of 128 values.

The Cortex-M55 tracks the faces. It compares each embedding with a maximum
of eight enrolled persons. The panel shows a box, a name and a similarity
for each face.

SDS ([Synchronous Data Stream](https://github.com/ARM-software/SDS-Framework))
records the model input and the results through USB. SDS can also send
recorded data to the detector in place of the camera.

<img src="images/panel-nasa-demo.png" alt="The AppKit-E8 panel during the NASA demo: an astronaut recognized as PERSON 1" width="300">

The application uses the
[Arm ExecuTorch template](https://github.com/Arm-Examples/ExecuTorch-template)
and its model conversion flow.

| AppKit-E8 (Cortex-M55 at 400 MHz, Ethos-U85-256) | |
|---|---|
| Detector | 15.2 ms NPU, 20.7 ms for each step |
| Embedder | 3.8 ms NPU for each face |
| Frame rate | 39 fps |
| Program in MRAM | 2.97 MB (int8) |
| LFW (6000 pairs) | 97.3 % float, 97.9 % int8 |

## Targets

| Target-type | Hardware | Function |
|---|---|---|
| **AppKit-E8** | [Alif Ensemble E8 AppKit](https://alifsemi.com/support/kits/ensemble-e8appkit/) | Camera, panel, joystick, SDS through USB |
| **SSE-320-U85** | Arm Corstone-320 FVP | Test image with three faces. A board is not necessary. |

## Prerequisites

- VS Code with the
  [Keil Studio Pack](https://marketplace.visualstudio.com/items?itemName=Arm.keil-studio-pack)
  (CMSIS Solution 1.70.0 or later) and the Python extension. Accept the tools
  from `vcpkg-configuration.json`. The free Keil MDK Community license is
  sufficient for Arm Compiler 6.
- [uv](https://docs.astral.sh/uv/), or Python 3.10 to 3.13 with pip.
- [ffmpeg](https://ffmpeg.org/), for the NASA demo only.
- macOS: Run the FVP in Docker. Refer to
  [FVPs on Mac](https://github.com/Arm-Examples/FVPs-on-Mac).
- AppKit-E8: [SEGGER J-Link](https://www.segger.com/downloads/jlink/) V8.42
  or later, and [Alif SETOOLS](https://alifsemi.com/support/software-tools/ensemble/).

## 1. Get the project

```bash
git clone https://github.com/Arm-Examples/ExecuTorch-Face-Recognition.git
cd ExecuTorch-Face-Recognition
./model_conversion/setup_venv.sh --uv --python 3.13
```

On Windows, use `model_conversion\setup_venv.bat`. Open the folder in VS Code.

The AI layer and the quantized models are in the repository. It is not
necessary to export the models.

## 2. Run on the FVP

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

The FVP times are not the times of the board.

## 3. Run on the AppKit-E8

### Connect the board

- **PRG USB** to the host: power and J-Link.
- **MCU USB (J2)** to the host with a data cable, for SDS (optional).
- The OV5675 camera and the MIPI DSI panel.
- **SW4** on `SEUART`. Do not change it.

### Prepare the board (one time)

1. In the VS Code user settings, set `"alif.setools.root"` to the SETOOLS folder.
2. Run the task **Alif: Install M55_HP debug stubs (AppKit-E8, single core configuration)**.
3. If `app-write-mram` gets no answer, push the reset button of the board.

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

## 4. Record and play back with SDS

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

## 5. NASA demo

The board learns two astronauts from NASA photos. Then it recognizes them in
a NASA video with four astronauts. SDS user flags operate the joystick.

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

`run` operates on macOS and Linux only. On Windows, select
`demo/nasa-demo.sdsio.yml` in the SDS view and start the playback. Push
**B** (enrol) and **C** (add) at the times that `make` shows. The VS Code
tasks **NASA demo: ...** do the same three steps.

## 6. Rebuild the models (optional)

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

## The webinar prompts

An AI coding agent with the CMSIS Developer Assistant made this application
from the ExecuTorch template. The agent got these three prompts:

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

| Problem | Remedy |
|---|---|
| A face stays unknown | Enrol a large, frontal face in good light. Add samples in the light of the demo. |
| No frames, or `SRAM1: power request failed` | Disconnect PRG USB for 40 s. Do the load again. |
| SDSIO-Server finds no USB device | Start the server, then reset the board. Use a data cable on J2. |
| Error 35 after a debugger reset | No action is necessary. The application recovers. |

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
