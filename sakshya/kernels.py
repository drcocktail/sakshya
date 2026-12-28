"""Our kernels, compiled for the card at hand with NVRTC, which comes with PyTorch, and launched through the driver.

They run on PyTorch's current stream, so a step that uses them can be recorded as a CUDA graph.
"""

import ctypes
import glob
import hashlib
import os
import site
import sys
from pathlib import Path

HERE = Path(__file__).parent
PAIRS = ((16, 16), (8, 8), (8, 4), (4, 4))
NAMES = [f"{k}<{kb},{vb}>" for k in ("attend_k", "prepare_k") for kb, vb in PAIRS] + ["combine_k", "add_norm_k", "gate_k"]
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float


def near(pattern):
    """A file of NVIDIA's wheels, or of a CUDA toolkit."""
    roots = [*site.getsitepackages(), site.getusersitepackages(), *(p for p in sys.path if p)]
    for root in dict.fromkeys(roots):
        for f in sorted(glob.glob(f"{root}/nvidia/{pattern}")):
            return f
    for f in sorted(glob.glob(f"/usr/local/cuda*/{pattern.split('/', 1)[1]}")):
        return f
    raise RuntimeError(f"cannot find {pattern}: the kernels need the NVIDIA wheels PyTorch installs")


def compiled(arch, cache=Path(os.environ.get("KERNEL_CACHE", HERE / "built-kernels"))):
    """(machine code, the compiled name of each kernel). No card is needed for this."""
    source = (HERE / "attend.cu").read_bytes()
    key = hashlib.sha256(source + "\n".join(NAMES).encode()).hexdigest()[:16]
    kept = cache / f"{arch}-{key}"
    if kept.with_suffix(".cubin").exists():
        return kept.with_suffix(".cubin").read_bytes(), kept.with_suffix(".txt").read_text().split()
    rtc = ctypes.CDLL(near("cuda_nvrtc/lib/libnvrtc.so*"))
    program = P()

    def check(code, what):
        if code:
            n = ctypes.c_size_t()
            rtc.nvrtcGetProgramLogSize(program, ctypes.byref(n))
            log = ctypes.create_string_buffer(n.value + 1)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"{what}: error {code}\n{log.value.decode(errors='replace')}")

    check(rtc.nvrtcCreateProgram(ctypes.byref(program), source, b"attend.cu", 0, None, None), "nvrtcCreateProgram")
    for name in NAMES:
        check(rtc.nvrtcAddNameExpression(program, name.encode()), name)
    options = [f"-arch={arch}", "-std=c++17", "-I" + str(Path(near("cuda_runtime/include/cuda_fp16.h")).parent)]
    check(rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*(o.encode() for o in options))), "compiling the kernels")
    lowered = []
    for name in NAMES:
        out = ctypes.c_char_p()
        check(rtc.nvrtcGetLoweredName(program, name.encode(), ctypes.byref(out)), name)
        lowered.append(out.value.decode())
    n = ctypes.c_size_t()
    check(rtc.nvrtcGetCUBINSize(program, ctypes.byref(n)), "nvrtcGetCUBINSize")
    code = ctypes.create_string_buffer(n.value)
    check(rtc.nvrtcGetCUBIN(program, code), "nvrtcGetCUBIN")
    rtc.nvrtcDestroyProgram(ctypes.byref(program))
    try:
        cache.mkdir(parents=True, exist_ok=True)
        for suffix, body in ((".txt", " ".join(lowered).encode()), (".cubin", code.raw)):  # the code last: its presence says both are whole
            part = kept.with_suffix(f"{suffix}.{os.getpid()}")
            part.write_bytes(body)
            part.replace(kept.with_suffix(suffix))
    except OSError:
        pass  # a read-only folder only means compiling again next time
    return code.raw, lowered


class Kernels:
    """The kernels on one card. Arguments are tensors, ints and floats, in the order attend.cu lists them."""

    def __init__(self, device):
        import torch

        self.torch, self.device, self.driver = torch, device, ctypes.CDLL("libcuda.so.1")
        torch.zeros(1, device=device)  # PyTorch's context is the one the code is loaded into
        with torch.cuda.device(device):
            code, lowered = compiled("sm_%d%d" % torch.cuda.get_device_capability(device))
            module = P()
            self.check(self.driver.cuModuleLoadData(ctypes.byref(module), code), "loading the kernels")
            self.f = {}
            for name, low in zip(NAMES, lowered):
                f = P()
                self.check(self.driver.cuModuleGetFunction(ctypes.byref(f), module, low.encode()), name)
                self.f[name] = f

    def check(self, code, what):
        if code:
            text = ctypes.c_char_p()
            self.driver.cuGetErrorString(code, ctypes.byref(text))
            raise RuntimeError(f"{what}: {text.value.decode() if text.value else code}")

    def run(self, name, blocks, threads, *args):
        held = [P(a.data_ptr()) if self.torch.is_tensor(a) else F(a) if isinstance(a, float) else I(a) for a in args]
        packed = (P * len(held))(*(ctypes.cast(ctypes.byref(a), P) for a in held))
        stream = P(self.torch.cuda.current_stream(self.device).cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.f[name], blocks, 1, 1, threads, 1, 1, 0, stream, packed, None), name)


if __name__ == "__main__":  # python -m sakshya.kernels sm_70
    code, names = compiled(sys.argv[1])
    print(f"{len(code):,} bytes for {sys.argv[1]}: {len(names)} kernels")
