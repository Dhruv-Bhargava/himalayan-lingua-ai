"""Report real CUDA capabilities and choose a tested precision policy."""

import importlib
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass

from .config import PROFILES

MIB = 1024**2


@dataclass(frozen=True)
class Hardware:
    cpu: str
    platform: str
    torch_version: str | None = None
    torch_cuda: str | None = None
    driver: str | None = None
    device: str | None = None
    gpu_name: str | None = None
    capability: tuple[int, int] | None = None
    free_mib: int = 0
    total_mib: int = 0
    bf16: bool = False
    cuda_ok: bool = False
    issue: str | None = None

    def report(self):
        return asdict(self)


def driver_version():
    if shutil.which("nvidia-smi"):
        try:
            completed = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=8,
                check=True,
            )
            return next(iter(completed.stdout.splitlines()), None)
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def torch_module():
    try:
        return importlib.import_module("torch")
    except (ImportError, OSError) as error:
        raise ValueError(
            "PyTorch is missing or failed to load. Run the notebook setup script."
        ) from error


def cuda_probe(torch, device, precision="fp32"):
    types = {"fp16": torch.float16, "bf16": torch.bfloat16}
    tensor = torch.ones((32, 32), device=device, requires_grad=True)
    with torch.autocast(
        "cuda", dtype=types.get(precision), enabled=precision != "fp32"
    ):
        value = (tensor @ tensor).float().mean()
    value.backward()
    torch.cuda.synchronize(device)
    if value.item() != 32.0 or not torch.isfinite(tensor.grad).all().item():
        raise ValueError("CUDA computation produced an unexpected result")


def detect(index=0):
    values = {
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "driver": driver_version(),
    }
    try:
        torch = torch_module()
    except ValueError as error:
        return Hardware(**values, issue=str(error))
    values.update(torch_version=str(torch.__version__), torch_cuda=torch.version.cuda)
    if not torch.version.cuda or not torch.cuda.is_available():
        return Hardware(
            **values, issue="No usable CUDA device for the installed PyTorch build"
        )
    if index >= torch.cuda.device_count():
        return Hardware(**values, issue="GPU index does not exist")
    device = f"cuda:{index}"
    try:
        with torch.cuda.device(index):
            cuda_probe(torch, device)
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info(device)
            values.update(
                device=device,
                gpu_name=torch.cuda.get_device_name(index),
                capability=torch.cuda.get_device_capability(index),
                free_mib=free // MIB,
                total_mib=total // MIB,
                bf16=torch.cuda.is_bf16_supported(including_emulation=False),
            )
    except (OSError, RuntimeError, ValueError) as error:
        return Hardware(
            **values, issue=f"CUDA compute probe failed ({type(error).__name__})"
        )
    return Hardware(**values, cuda_ok=True)


def choose_profile(config, hardware):
    for name in (
        ("base", "small", "tiny") if config.model == "auto" else (config.model,)
    ):
        profile = PROFILES[name]
        if hardware.free_mib >= profile.min_free_mib:
            return name, min(
                config.target_batch, config.micro_batch_cap, profile.micro_batch
            )
    raise ValueError(
        "Insufficient free GPU memory for the requested profile. Try tiny or free GPU memory."
    )


def choose_precision(config, hardware, torch):
    if config.precision == "auto":
        candidates = ["bf16", "fp16", "fp32"] if hardware.bf16 else ["fp16", "fp32"]
    else:
        candidates = [config.precision]
    for value in candidates:
        if value == "bf16" and not hardware.bf16:
            continue
        try:
            cuda_probe(torch, hardware.device, value)
        except (RuntimeError, ValueError):
            continue
        return value
    raise ValueError("Requested precision failed the CUDA computation probe")
