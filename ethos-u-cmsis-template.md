# Deploying a Model with the CMSIS-Executorch Template

This tutorial takes a PyTorch model to an Ethos-U NPU with the
[CMSIS-Executorch project template](https://github.com/Arm-Examples/CMSIS-Executorch).
The template is a CMSIS solution. It gets the ExecuTorch runtime and operators
from the [`PyTorch::ExecuTorch`](https://www.keil.arm.com/packs/executorch-pytorch/)
CMSIS pack and builds with CMSIS-Toolbox, so you don't need to build ExecuTorch
from source. You first build and run the template's starter model on the
Corstone-320 FVP, then change the model and run it again.

## What you will learn

- How the CMSIS-Toolbox describes the NPU to the exporter, so that the target
  configuration lives in one place.
- How the exported program becomes an *AI layer* that links only the operator
  components the model uses.
- What to change when you replace the model.

## Prerequisites

- Git, and VS Code with the
  [Keil Studio Pack](https://marketplace.visualstudio.com/items?itemName=Arm.keil-studio-pack)
  and [Python](https://marketplace.visualstudio.com/items?itemName=ms-python.python) extensions.
- Python `>=3.10,<3.14`, or [uv](https://docs.astral.sh/uv/) on `PATH`.
- macOS only: Docker Desktop. Arm ships no native FVP for macOS, so the template
  runs it in a container.

When you open the folder, the Arm Environment Manager installs CMSIS-Toolbox,
the compilers and the FVP listed in `vcpkg-configuration.json`. The command-line
steps below expect those tools on `PATH`, for example in the VS Code terminal.

## 1. Create the project

On GitHub, click **Use this template** on
[Arm-Examples/CMSIS-Executorch](https://github.com/Arm-Examples/CMSIS-Executorch).
Then clone your new repository and create the Python environment for the export:

```bash
git clone https://github.com/<you>/<your-app>.git
cd <your-app>
./setup_venv.sh            # .\setup_venv.bat on Windows; add --uv to use uv
```

`requirements.txt` pins the `executorch` wheel to the same version as the
`PyTorch::ExecuTorch` pack in the csolution. Keep the two versions in step: the
runtime in the pack must be able to read the `.pte` that the wheel produces.

## 2. Describe the target

Open `cmsis-executorch.csolution.yml`. Its `mlops:` node holds the only
description of the target in the project:

```yaml
mlops:
  npu:
    type: Ethos-U85
  vela:
    system: Ethos_U85_SYS_DRAM_Mid
    memory: Shared_Sram
  model:
    clayer: $AI-Layer$
    name: TinyCNN
    input-shape: 1x16x16x3
    calibration-samples: 2
```

Resolve it for the active target:

```bash
cbuild setup cmsis-executorch.csolution.yml --active SSE-320-U85 --packs
```

This writes `cmsis-executorch.cbuild-mlops.yml`, which lists the processor and
the NPU and Vela options of the target. The exporter reads this file, so you
never repeat the target settings in Python.

## 3. Export the model into the AI layer

```bash
python3 create_ai_layer.py cmsis-executorch.cbuild-mlops.yml
```

The script loads `model/model.py`, quantizes the model to int8 and builds an
`EthosUCompileSpec` from the options in the mlops file. It then delegates the
graph to the Ethos-U backend and writes `ai_layer/`:

| File | Content |
| ---- | ------- |
| `ai_layer.clayer.yml` | The pack components the program needs: runtime, backend and one component per operator |
| `model_pte.c`, `model_pte.h` | The program as a C array |
| `model.pte` | The same program, for inspection |

## 4. Build and run

```bash
cbuild cmsis-executorch.csolution.yml --active SSE-320-U85

FVP_Corstone_SSE-320 -f board/Corstone-320/fvp_config.txt --simlimit 60 \
    -a out/cmsis-executorch/SSE-320-U85/Debug/cmsis-executorch.axf
```

On macOS, run `.vscode/fvp.sh` with the same arguments. In VS Code, the CMSIS
view's **Build** and **Run** buttons do the same. The application prints the
NPU configuration, the logits and the test result:

```text
ExecuTorch Ethos-U85-256 application: 8720 byte model
Output: 10 element(s): -0.0142 0.0206 0.0601 -0.0886 0.0791 0.0522 -0.0301 -0.0775 -0.2800 -0.0095
Test_result: PASS
```

## 5. Change the model

Now feed TinyCNN 32x32 images instead of 16x16. Three places define the input
shape:

1. **The target:** in the `mlops:` node, set `input-shape: 1x32x32x3`.
   `create_ai_layer.py` passes this value to `get_model(input_shape)` and to
   `get_calibration_inputs(...)` in `model/model.py`. TinyCNN works out the size
   of its classifier from the input shape, so the model needs no change.
2. **The runner:** in `src/app_main.cpp`, the input buffer and its sizes are
   fixed. Make them match the new shape:

   ```cpp
   alignas(16) static float input_data[32 * 32 * 3];
   ...
   std::array<SizesType, 4> sizes{1, 32, 32, 3};
   ```

3. **The export and build:** repeat steps 2 to 4. If the new model uses other
   operators, the AI layer selects the matching pack components without any
   further edit.

To use a model of your own, replace the network in `model/model.py` and keep
the two functions `get_model` and `get_calibration_inputs`. Calibrate with
representative, preprocessed data, not the fixed samples of the starter model.
Give vision models NHWC input and permute it inside `forward()`, as TinyCNN
does. Vela then folds the permutation into the first convolution, so the NPU
does not spend an extra operation reordering the input.

## 6. Target another NPU

`cmsis-executorch-u55.csolution.yml` describes Corstone-300 with an
Ethos-U55-128. Switching NPUs works the same way as before: select that solution
and repeat all three steps for `--active SSE-300-U55`. The AI layer depends on
the target, so export it again every time you switch. To pass additional Vela
options, such as `--optimise Size`, add them under `vela: misc:`.

## Next steps

- [documentation/mlops-flow.md](https://github.com/Arm-Examples/CMSIS-Executorch/blob/main/documentation/mlops-flow.md)
  in the template walks through the `mlops:` hand-over in detail.
- [Ethos-U quantization](../arm-ethos-u-quantization.md) and
  [partitioner](../arm-ethos-u-partitioner.md) explain the export options
  that `create_ai_layer.py` uses.
- [Ethos-U troubleshooting](../arm-ethos-u-troubleshooting.md) covers problems
  that the export or a run on the FVP can hit.
