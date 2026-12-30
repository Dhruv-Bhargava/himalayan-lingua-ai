# Hardware report

Detected on the development laptop during Phase 00 using Windows CIM, PowerShell drive reporting, and CLI version commands. Free RAM and disk are snapshots.

| Component | Detected |
| --- | --- |
| OS | Windows 11 Home Single Language, 64-bit, version 10.0.26300 |
| CPU | 12th Gen Intel Core i5-1235U, 10 physical cores, 12 logical processors |
| RAM | 16 GiB installed, 15.68 GiB visible, 5.48 GiB available |
| Storage | D: workspace volume, 178.78 GiB free. C: system volume, 85.11 GiB free |
| GPU | Intel Iris Xe Graphics, driver 32.0.101.5542 |
| CUDA | No NVIDIA GPU enumerated. Neither nvidia-smi nor nvcc was on PATH |
| Python | CPython 3.14.2 default, 3.13.7 and uv-managed 3.12.16 available. No supported Windows CPython 3.11 detected |
| CLI | uv 0.13.9, Git 2.50.1.windows.1, Node 24.19.0, npm 11.17.0, pnpm 12.21.0, FFmpeg 9.1 |
| Extra tools | Docker CLI 29.9.3, WSL and winget launchers. Docker daemon and WSL distributions were outside this inspection |
| Lint and tests | Ruff and pytest were absent from global PATH. The dev dependency group supplies both |

Use the installed 3.12 for Phase 00. Default to one server worker and a future data job budget of one worker and 512 MiB. Keep inference and data workflows CPU-compatible and reserve heavy training for an approved remote GPU environment.
