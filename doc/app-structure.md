# ExecuTorch face recognition application

## Project Targets

> **Prompt:** explain me the targets

The [CMSIS solution](../cmsis-u85/cmsis-u85.csolution.yml) defines two targets. Both use the same recognition pipeline and the same ExecuTorch AI layer compiled for the Ethos-U85-256.

| Target | Platform | What it runs |
|---|---|---|
| `AppKit-E8` | Physical Alif Ensemble E8 AppKit with a Cortex-M55 HP core | Live recognition from the OV5675 camera, with results on the LCD. The joystick controls enrolment, and USB SDS supports recording and playback. |
| `SSE-320-U85` | Arm Corstone-320 Fixed Virtual Platform (FVP) with a simulated Cortex-M85 | A repeatable test using a built-in three-face image. It prints recognition results and a pass/fail verdict. No physical board is required. |

## Architecture

> **Prompt:** explain the structure of this application

The application detects, tracks, and recognizes faces on an Arm Cortex-M system with an Ethos-U85 NPU. The AppKit-E8 uses its OV5675 camera, LCD panel, joystick, and USB SDS connection. The Corstone-320 FVP target (`SSE-320-U85`) runs the same recognition pipeline on a built-in three-face image and reports pass or fail.

The board layer initializes the target and starts RTX. Its `app` thread calls `app_main()`. The [CMSIS solution](../cmsis-u85/cmsis-u85.csolution.yml) selects the board and AI layers, and the [CMSIS project](../cmsis-u85/cmsis-u85.cproject.yml) selects the shared and target-specific sources.

1. The application takes a 416×416 RGB frame from the camera, SDS playback, or the FVP test image.
2. YOLO26n runs on the Ethos-U85. CPU post-processing produces face boxes, confidence scores, and five landmarks per face.
3. The tracker associates detections across frames and accumulates evidence for each identity.
4. The application aligns selected faces using their landmarks and invokes MobileFaceNet on the NPU to get a 128-value embedding. The recognizer compares it with enrolled people using cosine similarity.
5. The AppKit-E8 shows boxes, names, and similarities on the LCD. SDS can record model input, detection results, and optionally the rendered panel. The gallery holds up to eight people in RAM and is cleared by reset.

| Path | Responsibility |
|---|---|
| [app_face.cpp](../cmsis-u85/src/app_face.cpp) | Starts the application threads, coordinates the frame loop, and publishes results and diagnostics. |
| [detector.cpp](../cmsis-u85/src/detector.cpp) and [arm_embedded_module.cpp](../cmsis-u85/src/arm_embedded_module.cpp) | Load the embedded ExecuTorch program, invoke its detection and embedding methods, and decode detector outputs. |
| [tracker.c](../cmsis-u85/src/tracker.c) and [recognizer.c](../cmsis-u85/src/recognizer.c) | Associate faces across frames, align crops, compare embeddings, and manage enrolment. |
| [Board layers](../cmsis-u85/board/) | Target startup, peripheral configuration, and NPU setup. |
| [AI layer](../cmsis-u85/ai_layer/) | Generated `FaceRecognition.pte`, its C wrapper, and the CMSIS layer definition. |
| [Model development](../model/face/) and [conversion](../model_conversion/) | Train, evaluate, and quantize models. Export `FaceRecognition.pt2` and lower it with ExecuTorch and Vela into the generated AI layer. |
| [SDS](../sds/), [demo](../demo/), and [tools](../tools/) | Stream definitions, the host-side NASA demo, and debugger log tooling. |

## Threads

> **Prompt:** how many threads are running and what is executed in each thread

The AppKit-E8 creates five application-owned threads when the peripherals and SDS initialize successfully.

| Thread | RTX priority | Work |
|---|---|---|
| `app` | Normal | Selects inputs, invokes both NPU methods, runs tracking and recognition, prepares display jobs, and handles SDS input and detection records. |
| `camera` | Above Normal during capture, Below Normal during conversion | Takes ISP frames, converts to model input, and publishes a complete input slot. Skips conversion while an unread frame is pending. |
| `display` | Below Normal | Draws overlays and status, presents the framebuffer, waits for the LCD refresh, and optionally records the panel stream. |
| `joystick` | Low | Polls physical controls and SDS remote flags and passes enrolment, selection, and deletion commands to `app`. |
| `sdsControl` | Normal1 | Performs periodic exchanges with the SDS host and handles connection state and recovery. |

The FVP creates one application thread, `app`. It processes the built-in test image, prints the result, and then sleeps. It has neither SDS thread. See the [FVP entry point](../cmsis-u85/board/Corstone-320/main.c) and [SDS application integration](../cmsis-u85/src/rec_play.c).

## SDS-specific threads

> **Prompt:** are there no sds specific threads

The AppKit-E8 has two dedicated SDS threads. The application creates `sdsControl`, which manages the connection to the host. The SDS library creates `sdsThread` inside `sdsInit()` to fill playback buffers and drain recording buffers through the transport. One worker serves all streams.

That brings the AppKit-E8 total to six across the application and SDS library, before counting RTX and USB middleware threads.

## Live-camera message sequence

> **Prompt:** can you create a message sequence diagram that shows how camera, app, and display works together

The camera input slots and LCD framebuffers are separate buffer pairs.

```mermaid
sequenceDiagram
    participant C as camera thread
    participant A as app thread
    participant D as display thread
    participant P as LCD panel (hardware)

    C->>C: Capture frame N and convert to RGB model input
    C-->>A: Publish input slot and signal g_slot_event
    A->>A: Claim input and run detection, tracking, recognition
    A->>A: Acquire g_display_idle and prepare back buffer
    A-->>D: Publish display job and release g_display_go
    par Process the next frame
        C->>C: Convert frame N+1 into the other input slot
        C-->>A: Publish frame N+1
        A->>A: Process frame N+1
    and Display the current frame
        D->>D: Draw overlays and clean the framebuffer cache
        D->>P: Request framebuffer swap
        P-->>D: Swap takes effect at refresh
        D-->>A: Release g_display_idle
    end
    A->>A: Acquire g_display_idle and prepare the next display job
```

The `app` thread can process the next input while the display thread works on the current frame. The display thread releases `g_display_idle` after the swap takes effect and any requested SDS panel write finishes. The semaphore lets `app` know it can reuse the old panel buffer.

## LCD panel lifeline

> **Prompt:** is LCD panel another thread

The LCD panel is hardware. Its lifeline shows when the framebuffer swap takes effect at refresh. The `display` thread requests the swap, waits for it to take effect, and signals `app` that it can reuse the old buffer.
