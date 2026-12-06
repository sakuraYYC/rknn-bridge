"""Compiler environments selected by the target SoC."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    family: str
    version: str

    @property
    def image(self) -> str:
        return f"rknn-bridge/{self.family}:{self.version}"


_LEGACY = Profile("toolkit1", "1.7.5")
_MODERN = Profile("toolkit2", "2.5.0")

PROFILES = {
    "rk1806": _LEGACY,
    "rk1808": _LEGACY,
    "rk3399pro": _LEGACY,
    "rv1109": _LEGACY,
    "rv1126": _LEGACY,
    "rk2118": _MODERN,
    "rk3562": _MODERN,
    "rk3566": _MODERN,
    "rk3568": _MODERN,
    "rk3576": _MODERN,
    "rk3588": _MODERN,
    "rv1103": _MODERN,
    "rv1103b": _MODERN,
    "rv1106": _MODERN,
    "rv1106b": _MODERN,
    "rv1126b": _MODERN,
}

INT8_ONLY = frozenset({"rv1103", "rv1103b", "rv1106", "rv1106b"})


def canonical_target(target: str) -> str:
    chip = target.strip().lower()
    if chip in {"rk1820", "rk1828", "rk3572"}:
        raise ValueError(f"{chip} 使用 RKNN3-Toolkit，本版本只接入一代和二代 SDK。")
    return "rk3588" if chip == "rk3588s" else chip


def get_profile(target: str) -> Profile:
    try:
        return PROFILES[canonical_target(target)]
    except KeyError:
        raise ValueError(
            f"无法识别芯片 {target!r}。可选目标：{', '.join(sorted(PROFILES))}。"
        ) from None
