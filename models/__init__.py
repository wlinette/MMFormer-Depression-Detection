from .MultiModalDepDet import MultiModalDepDet

__all__ = ["DepMamba", "MultiModalDepDet"]


def __getattr__(name):
    if name == "DepMamba":
        from .DepMamba import DepMamba

        globals()[name] = DepMamba
        return DepMamba
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
