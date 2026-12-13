"""Trajectory ownership and frame iteration, independent of any observable."""
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import MDAnalysis as mda
from mds.config import FrameRange


@contextmanager
def open_trajectory(topology: Path, trajectory: Path):
    if not topology.is_file():
        raise FileNotFoundError(f"Missing topology: {topology}")
    universe = mda.Universe(str(topology), str(trajectory))
    try:
        yield universe
    finally:
        universe.trajectory.close()


@dataclass
class AnalysisContext:
    """Borrow a Universe; each scan reloads frames before applying transforms.

    Transforms may mutate current coordinates. Do not share a context across
    concurrent tasks. File-backed readers reload coordinates on each scan;
    copy in-memory Universes before reusing mutating preprocessing pipelines.
    """
    universe: Any
    frames: FrameRange = field(default_factory=FrameRange)
    source: dict = field(default_factory=dict)

    def iter_frames(self, transforms=()):
        for index in self.frames.indices(len(self.universe.trajectory)):
            ts = self.universe.trajectory[index]
            for transform in transforms:
                transform.apply(ts.dimensions)
            yield index, ts
