"""Legacy-compatible RMSF, PCA and FEL exports, with provenance JSON."""
from dataclasses import asdict
import csv
import json
import numpy as np
from mds.core.results import AtomIdentity, PCAModel


def write_metadata(path, metadata):
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def export_rmsf(result, output):
    values = result.values_A
    np.savetxt(output / "rmsf_ca.dat", np.column_stack(([a.resid for a in result.atoms], values)),
               header="resid rmsf_A", comments="", fmt=["%d", "%.8f"])
    with (output / "rmsf_ca.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["ca_index", "atom_index", "segid", "resid", "resname", "rmsf_A"])
        for i, (atom, value) in enumerate(zip(result.atoms, values), 1):
            writer.writerow([i, atom.index, atom.segid, atom.resid, atom.resname, value])
    write_metadata(output / "rmsf_metadata.json", dict(result.metadata, atoms=[asdict(a) for a in result.atoms]))


def export_pca(model, projection, output):
    n = projection.scores.shape[1]
    np.savetxt(output / "pca_projection.dat",
               np.column_stack((projection.frames, projection.scores, projection.times_ps)),
               header="frame " + " ".join(f"PC{i+1}" for i in range(n)) + " time_ps", comments="",
               fmt=["%d"] + ["%.8f"] * n + ["%.6f"])
    np.savez_compressed(output / "pca_model.npz", mean=model.mean, components=model.components,
                        explained_variance=model.explained_variance,
                        explained_variance_ratio=model.explained_variance_ratio,
                        atoms_json=json.dumps([asdict(a) for a in model.atoms]),
                        metadata_json=json.dumps(model.metadata))
    write_metadata(output / "pca_metadata.json", dict(model.metadata, atoms=[asdict(a) for a in model.atoms]))


def load_pca_model(path):
    """Load the numeric model without pickle or an estimator version dependency."""
    with np.load(path, allow_pickle=False) as data:
        atoms = tuple(AtomIdentity(**a) for a in json.loads(str(data["atoms_json"])))
        return PCAModel(data["mean"].copy(), data["components"].copy(),
                        data["explained_variance"].copy(), data["explained_variance_ratio"].copy(),
                        atoms, json.loads(str(data["metadata_json"])))


def export_fel(result, output):
    np.savez_compressed(output / "fel_grid.npz", free_energy_kJ_mol=result.free_energy_kJ_mol,
                        counts=result.counts, xedges=result.xedges, yedges=result.yedges,
                        temperature_K=result.metadata["temperature_K"])
    write_metadata(output / "fel_metadata.json", result.metadata)
