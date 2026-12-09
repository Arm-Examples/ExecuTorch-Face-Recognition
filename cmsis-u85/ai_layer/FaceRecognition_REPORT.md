# Input report: FaceRecognition

- input: `model/face/FaceRecognition.pt2`
- input type: `.pt2`
- execution: `CPU with Ethos-U acceleration`
- parameters: `{}`
- optimization: `default`
- CMSIS-NN required: `no`
- methods: `detect, embed, DETECT_SIZE, DETECT_ANCHORS, EMBED_SIZE, EMBED_DIM`

## Required ExecuTorch version

- pack: PyTorch::ExecuTorch@1.6.0

## CPU fallback operators

- `quantized_decomposed::dequantize_per_tensor.out`

## Vela report

- accelerator: `ethos-u85-256`
- system config: `Ethos_U85_SRAM_MRAM`
- memory mode: `Shared_Sram`

```text
Network summary for out
Accelerator configuration               Ethos_U85_256
System configuration              Ethos_U85_SRAM_MRAM
Memory mode                               Shared_Sram
Accelerator clock                                 400 MHz
Design peak SRAM bandwidth                      11.92 GB/s
Design peak Off-chip Flash bandwidth             0.72 GB/s

Total SRAM used                               1223.05 KiB
Total Off-chip Flash used                     1855.75 KiB

CPU operators = 0 (0.0%)
NPU operators = 130 (100.0%)

Average SRAM bandwidth                           3.27 GB/s
Input   SRAM bandwidth                          29.63 MB/batch
Weight  SRAM bandwidth                          20.24 MB/batch
Output  SRAM bandwidth                          10.49 MB/batch
Total   SRAM bandwidth                          61.51 MB/batch
Total   SRAM bandwidth            per input     61.51 MB/inference (batch size 1)

Average Off-chip Flash bandwidth                 0.11 GB/s
Input   Off-chip Flash bandwidth                 0.00 MB/batch
Weight  Off-chip Flash bandwidth                 2.03 MB/batch
Output  Off-chip Flash bandwidth                 0.00 MB/batch
Total   Off-chip Flash bandwidth                 2.03 MB/batch
Total   Off-chip Flash bandwidth  per input      2.03 MB/inference (batch size 1)

Neural network macs                        1080031004 MACs/batch


Network summary for out
Accelerator configuration               Ethos_U85_256
System configuration              Ethos_U85_SRAM_MRAM
Memory mode                               Shared_Sram
Accelerator clock                                 400 MHz
Design peak SRAM bandwidth                      11.92 GB/s
Design peak Off-chip Flash bandwidth             0.72 GB/s

Total SRAM used                                599.17 KiB
Total Off-chip Flash used                     1003.05 KiB

CPU operators = 0 (0.0%)
NPU operators = 53 (100.0%)

Average SRAM bandwidth                           4.14 GB/s
Input   SRAM bandwidth                           8.05 MB/batch
Weight  SRAM bandwidth                           5.57 MB/batch
Output  SRAM bandwidth                           2.94 MB/batch
Total   SRAM bandwidth                          17.09 MB/batch
Total   SRAM bandwidth            per input     17.09 MB/inference (batch size 1)

Average Off-chip Flash bandwidth                 0.24 GB/s
Input   Off-chip Flash bandwidth                 0.00 MB/batch
Weight  Off-chip Flash bandwidth                 0.96 MB/batch
Output  Off-chip Flash bandwidth                 0.00 MB/batch
Total   Off-chip Flash bandwidth                 0.98 MB/batch
Total   Off-chip Flash bandwidth  per input      0.98 MB/inference (batch size 1)

Neural network macs                         233848064 MACs/batch
```
