"""Read explicit kelvin labels from trajectory paths, without a guessed default."""
from pathlib import Path
import math
import re


def infer_temperature(trajectory: Path) -> float:
    path = Path(trajectory)
    labels = []
    for part in path.parent.parts:
        match = re.fullmatch(r"(\d+(?:\.\d+)?)K", part, flags=re.IGNORECASE)
        if match:
            labels.append(float(match.group(1)))
    labels.extend(float(value) for value in re.findall(
        r"(?:^|[-_])(\d+(?:\.\d+)?)K(?=[-_]|$)", path.stem, flags=re.IGNORECASE))
    temperatures = set(labels)
    if len(temperatures) != 1:
        reason = "Conflicting temperature labels" if temperatures else "No temperature label such as 300K"
        raise ValueError(f"{reason} in {path}; specify --temperature in kelvin")
    temperature = temperatures.pop()
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f"Invalid temperature in {path}; specify --temperature in kelvin")
    return temperature
