"""Stub torchaudio when its native lib does not load (phone: torch 2.15 has no matching ARM torchaudio).
Speaker and MOS models only need plain torch for features; anything that really calls torchaudio fails loudly."""
import sys, types


def install():
    try:
        import torchaudio  # noqa: F401
        return
    except OSError:
        pass
    for k in [k for k in sys.modules if k.startswith("torchaudio")]:
        del sys.modules[k]

    class _Missing:
        def __init__(self, name): self.name = name
        def __call__(self, *a, **k): raise RuntimeError(f"torchaudio stub: {self.name} is not available")
        def __getattr__(self, a):
            if a.startswith("__"):
                raise AttributeError(a)
            return _Missing(f"{self.name}.{a}")

    def mod(name):
        m = types.ModuleType(name)
        def ga(a, n=name):
            if a.startswith("__"):
                raise AttributeError(a)
            return _Missing(f"{n}.{a}")
        m.__getattr__ = ga
        m.__path__ = []
        sys.modules[name] = m
        return m
    ta = mod("torchaudio")
    ta.__version__ = "0.0-stub"
    for sub in ("transforms", "functional", "compliance", "backend", "io", "sox_effects", "_extension"):
        setattr(ta, sub, mod("torchaudio." + sub))
    def compute_deltas(specgram, win_length=5, mode="replicate"):  # same math as torchaudio.functional
        import torch
        n = (win_length - 1) // 2
        shape = specgram.shape
        x = specgram.reshape(1, -1, shape[-1])
        x = torch.nn.functional.pad(x, (n, n), mode=mode)
        k = torch.arange(-n, n + 1, dtype=x.dtype, device=x.device).repeat(x.shape[1], 1, 1)
        out = torch.nn.functional.conv1d(x, k, groups=x.shape[1]) / (n * (n + 1) * (2 * n + 1) / 3)
        return out.reshape(shape)
    ta.functional.compute_deltas = compute_deltas
    # compliance/kaldi.py (fbank, mfcc) is pure torch: load the real file from the installed wheel
    import importlib.util, os, site
    for d in site.getsitepackages():
        p = os.path.join(d, "torchaudio", "compliance", "kaldi.py")
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("torchaudio.compliance.kaldi", p)
            k = importlib.util.module_from_spec(spec); sys.modules[spec.name] = k; spec.loader.exec_module(k)
            ta.compliance.kaldi = k
            break
