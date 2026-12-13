"""Compatibility imports for the original standalone PBC helpers."""
from pathlib import Path
import sys

_src = str(Path(__file__).resolve().parent / "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

from mds.preprocessing.pbc import protein_bond_tree, make_protein_whole

__all__ = ["protein_bond_tree", "make_protein_whole"]
