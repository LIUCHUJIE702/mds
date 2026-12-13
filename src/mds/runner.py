"""Batch orchestration; calculations themselves do not know output paths."""
import csv
import traceback
from mds.config import BatchConfig, DistanceConfig
from mds.core.trajectory import AnalysisContext, open_trajectory
from mds.analyses.distance import calculate_distance
from mds.io.export import export_distance
from mds.io.output import create_run_directory


def run_distance_batch(config: DistanceConfig, batch: BatchConfig) -> int:
    root = batch.data.resolve()
    if not root.is_dir():
        raise ValueError(f"Data directory missing: {root}")
    inputs = sorted(p for p in root.rglob("*.xtc") if batch.match.lower() in str(p.relative_to(root)).lower())
    if not inputs:
        raise ValueError("No matching XTC files")
    run = batch.output.resolve() / f"{config.region1[0]}-{config.region1[1]}＆{config.region2[0]}-{config.region2[1]}"
    run = create_run_directory(run, reuse=batch.reuse_output)
    print(f"Output: {run}", flush=True)
    fields = ["trajectory", "status", "region1", "region2", "frames", "mean_A", "variance_A2",
              "sample_variance_A2", "std_A", "min_A", "max_A", "region1_atoms", "region2_atoms",
              "region1_topology", "region2_topology", "error"]
    failed = 0
    with (run / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for index, trajectory in enumerate(inputs, 1):
            relative = trajectory.relative_to(root)
            output = run / relative.parent / trajectory.stem
            output.mkdir(parents=True, exist_ok=batch.reuse_output)
            row = dict(trajectory=str(relative), status="failed",
                       region1="-".join(map(str, config.region1)), region2="-".join(map(str, config.region2)))
            print(f"[{index}/{len(inputs)}] {relative}", flush=True)
            try:
                with open_trajectory(trajectory.with_suffix(".tpr"), trajectory) as universe:
                    context = AnalysisContext(universe, config.frames, {
                        "trajectory": str(trajectory.resolve()),
                        "topology": str(trajectory.with_suffix(".tpr").resolve()),
                    })
                    result = calculate_distance(context, config)
                export_distance(result, output, batch.bins)
                if batch.plot:
                    from mds.plotting.distance import plot_distance
                    plot_distance(result, output / "distance_distribution.png", batch.bins)
                row.update(result.statistics)
                row["status"] = "ok"
                print(f"  {row['frames']} frames; mean={row['mean_A']:.4f} A; variance={row['variance_A2']:.4f} A^2", flush=True)
            except Exception as exc:
                failed += 1
                row["error"] = str(exc)
                (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"  FAILED: {exc}", flush=True)
            writer.writerow(row)
            f.flush()
    print(f"Completed: {len(inputs)-failed} succeeded, {failed} failed. Summary: {run / 'summary.csv'}", flush=True)
    return int(failed > 0)


def run_analysis_batch(distance_config, coordinate_config, batch, analyses, fel_config=None):
    """Share aligned coordinates; FEL depends on and exports a PCA projection."""
    from mds.preprocessing.alignment import collect_aligned_coordinates
    from mds.analyses.rmsf import calculate_rmsf
    from mds.analyses.pca import fit_pca, project_pca
    from mds.analyses.fel import calculate_fel
    from mds.io.conformational import export_rmsf, export_pca, export_fel, write_metadata

    tasks = set(analyses)
    if not tasks or tasks - {"distance", "rmsf", "pca", "fel"}:
        raise ValueError("Unknown or empty analysis selection")
    if "fel" in tasks:
        tasks.add("pca")
    root = batch.data.resolve()
    if not root.is_dir():
        raise ValueError(f"Data directory missing: {root}")
    inputs = sorted(p for p in root.rglob("*.xtc") if batch.match.lower() in str(p.relative_to(root)).lower())
    if not inputs:
        raise ValueError("No matching XTC files")
    run = create_run_directory(batch.output, reuse=batch.reuse_output)
    write_metadata(run / "run.json", {"analyses": sorted(tasks), "bins": batch.bins,
                   "temperature_K": None if fel_config is None else fel_config.temperature,
                   "temperature_source": "per-trajectory path labels" if fel_config is None and "fel" in tasks else "explicit" if "fel" in tasks else "unused",
                   "pca_scope": "each trajectory fitted independently"})
    failed = 0
    print(f"Output: {run}", flush=True)
    fields = ["trajectory", "status", "analyses", "frames", "mean_distance_A", "mean_rmsf_A",
              "max_rmsf_A", "pc1_variance_ratio", "pc2_variance_ratio", "temperature_K", "error"]
    with (run / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, trajectory in enumerate(inputs, 1):
            relative = trajectory.relative_to(root)
            output = run / relative.parent / trajectory.stem
            output.mkdir(parents=True, exist_ok=batch.reuse_output)
            row = dict(trajectory=str(relative), status="failed", analyses=",".join(sorted(tasks)))
            print(f"[{index}/{len(inputs)}] {relative}", flush=True)
            try:
                if "fel" in tasks:
                    from mds.config import FELConfig
                    from mds.core.temperature import infer_temperature
                    trajectory_fel = fel_config or FELConfig(infer_temperature(trajectory), batch.bins)
                    row["temperature_K"] = trajectory_fel.temperature
                    print(f"  FEL temperature: {trajectory_fel.temperature:g} K", flush=True)
                with open_trajectory(trajectory.with_suffix(".tpr"), trajectory) as universe:
                    context = AnalysisContext(universe, distance_config.frames, {
                        "trajectory": str(trajectory.resolve()),
                        "topology": str(trajectory.with_suffix(".tpr").resolve()),
                    })
                    if "distance" in tasks:
                        result = calculate_distance(context, distance_config)
                        export_distance(result, output, batch.bins)
                        if batch.plot:
                            from mds.plotting.distance import plot_distance
                            plot_distance(result, output / "distance_distribution.png", batch.bins)
                        row.update(frames=len(result.frames), mean_distance_A=result.statistics["mean_A"])
                    if tasks & {"rmsf", "pca"}:
                        data = collect_aligned_coordinates(context, coordinate_config)
                        row["frames"] = len(data.frames)
                # Results no longer depend on the open reader.
                if "rmsf" in tasks:
                    rmsf = calculate_rmsf(data)
                    export_rmsf(rmsf, output)
                    row.update(mean_rmsf_A=float(rmsf.values_A.mean()), max_rmsf_A=float(rmsf.values_A.max()))
                    if batch.plot:
                        from mds.plotting.conformational import plot_rmsf
                        plot_rmsf(rmsf, output / "rmsf_ca.png")
                if "pca" in tasks:
                    model = fit_pca(data)
                    projection = project_pca(data, model)
                    export_pca(model, projection, output)
                    row.update(pc1_variance_ratio=float(model.explained_variance_ratio[0]),
                               pc2_variance_ratio=float(model.explained_variance_ratio[1]))
                    if batch.plot:
                        from mds.plotting.conformational import plot_pca
                        plot_pca(projection, output / "pca_pc1_pc2.png")
                if "fel" in tasks:
                    fel = calculate_fel(projection.scores[:, :2], trajectory_fel, metadata=dict(
                        projection.metadata, x_label="PC1 (Å)", y_label="PC2 (Å)",
                        temperature_source="explicit" if fel_config is not None else "trajectory path labels",
                        pca_scope="this trajectory; axes are not shared across independently fitted models",
                        frame_ids=projection.frames.tolist(), time_ps=projection.times_ps.tolist()))
                    export_fel(fel, output)
                    if batch.plot:
                        from mds.plotting.conformational import plot_fel
                        plot_fel(fel, output / "FEL_PC1_PC2.png")
                row["status"] = "ok"
                print(f"  {row['frames']} frames; completed {row['analyses']}", flush=True)
            except Exception as exc:
                failed += 1
                row["error"] = str(exc)
                (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"  FAILED: {exc}", flush=True)
            writer.writerow(row)
            stream.flush()
    print(f"Completed: {len(inputs)-failed} succeeded, {failed} failed. Summary: {run / 'summary.csv'}", flush=True)
    return int(failed > 0)
