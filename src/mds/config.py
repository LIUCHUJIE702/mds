"""Validated configuration shared by Python callers and the CLI."""
from dataclasses import dataclass, field
from pathlib import Path
import math


@dataclass(frozen=True)
class FrameRange:
    start: int = 0
    stop: int | None = None
    step: int = 1

    def __post_init__(self):
        if self.start < 0 or self.step < 1 or (self.stop is not None and self.stop <= self.start):
            raise ValueError("Invalid frame range or step")

    def indices(self, length: int) -> range:
        frames = range(length)[slice(self.start, self.stop, self.step)]
        if not frames:
            raise ValueError("No frames in requested range")
        return frames


@dataclass(frozen=True)
class DistanceConfig:
    region1: tuple[int, int] = (2375, 2387)
    region2: tuple[int, int] = (2417, 2435)
    first_residue: int = 2143
    segid: str | None = None
    frames: FrameRange = field(default_factory=FrameRange)
    make_whole: bool = True

    def __post_init__(self):
        for region in (self.region1, self.region2):
            if len(region) != 2 or region[0] > region[1]:
                raise ValueError("Region start must not exceed end (both ends inclusive)")


@dataclass(frozen=True)
class BatchConfig:
    data: Path
    output: Path
    match: str = ""
    bins: int = 50
    plot: bool = True
    reuse_output: bool = False

    def __post_init__(self):
        if self.bins < 1:
            raise ValueError("Bins must be positive")


@dataclass(frozen=True)
class CoordinateConfig:
    selection: str = "protein and name CA"
    fit_selection: str = "protein and name CA"
    segid: str | None = None
    make_whole: bool = True
    max_coordinate_mb: float = 1024.

    def __post_init__(self):
        if not self.selection.strip() or not self.fit_selection.strip():
            raise ValueError("Analysis and fit selections must not be empty")
        if not math.isfinite(self.max_coordinate_mb) or self.max_coordinate_mb <= 0:
            raise ValueError("Coordinate memory limit must be finite and positive")


@dataclass(frozen=True)
class FELConfig:
    temperature: float
    bins: int = 50

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive (K)")
        if self.bins < 1:
            raise ValueError("Bins must be positive")
