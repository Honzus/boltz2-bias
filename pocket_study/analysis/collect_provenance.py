"""Collect run provenance (cluster-only; NOT part of ``make all``).

WARNING: this needs SLURM (``sacct``), the full ``runs/`` and ``sampling/`` trees and the
original Python environment. Writing into ``results/provenance/`` OVERWRITES the frozen
snapshot that the report cites (timestamps, hostnames and checksums would change), so
``--out`` is required and has no default. Point it at a scratch directory unless you really
mean to refresh the snapshot.

    PYTHONPATH=. python -m analysis.collect_provenance --out /path/to/new_provenance

Everything written is derived from artifacts outside the narrative documents: SLURM
accounting, the Boltz output directories, the saved alignments and the Python environment.

Part 1, original two-arm benchmark (scale15, scale12; SLURM jobs from ``--jobs``):
  sacct_jobs.txt             SLURM accounting rows for the inference jobs
  pip_freeze.txt             frozen package list of the inference/analysis environment
  hparams_diff.txt           unified diff of the two Boltz hparams.yaml files + manifest summary
  run_timing_from_mtimes.csv wall-clock per arm estimated from file modification times
  file_inventory.csv         every predicted CIF and confidence JSON with sha256
  msa_manifest_check.csv     recomputed sha256 / sequence counts vs sampling/msa_manifest.csv
  environment.json           interpreter, package versions, host, GPU driver (if visible)
Part 2, all eight grid arms (SLURM jobs from ``--grid-jobs``; ``--skip-grid`` to omit):
  grid_sacct_jobs.txt, grid_run_timing.csv, grid_msa_manifest_check.csv, grid_provenance.json
  (processed-MSA .npz depth audit, hparams diffs vs scale15, subsampled-MSA manifest checks)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import importlib.metadata as md
import json
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

from analysis.arms import ARM_REGISTRY, MAIN_ARMS
from analysis.checksums import sha256

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOBS = ("329931", "329935")
DEFAULT_GRID_JOBS = ("329931", "329935", "332397", "332398", "332399")
PACKAGES = ("boltz", "torch", "gemmi", "scikit-learn", "scipy", "numpy", "pandas", "rdkit",
            "biopython", "joblib", "pyyaml", "requests", "pytorch-lightning")


def run(cmd: list[str], timeout: int = 60) -> str | None:
    """Run an external command and return its stdout, or None if it is missing or times out."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def sacct_jobs(job_ids: tuple[str, ...], out: Path) -> str | None:
    """Save SLURM accounting rows (run time, node, state) for the given job ids to sacct_jobs.txt."""
    fmt = "JobID,JobName%24,Partition,NodeList,Start,End,Elapsed,ExitCode,State,AllocTRES%48,MaxRSS,WorkDir%70"
    text = run(["sacct", "-j", ",".join(job_ids), "--format=" + fmt, "-P"])
    if text is None:
        text = "sacct not available on this host\n"
    (out / "sacct_jobs.txt").write_text(text)
    return text


def freeze_env(out: Path) -> None:
    """Write the installed package versions to pip_freeze.txt."""
    text = run(["uv", "pip", "freeze", "--python", sys.executable], timeout=120)
    if not text:
        dists = sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower())
        text = "".join(f"{d.metadata['Name']}=={d.version}\n" for d in dists)
    (out / "pip_freeze.txt").write_text(text)


def hparams_diff(out: Path) -> dict:
    """Diff the Boltz hparams.yaml of the two main arms and count templates/constraints in each run manifest; write hparams_diff.txt."""
    paths = {arm: ROOT / "runs" / arm / "boltz_results_inputs" / "lightning_logs" / "version_0" / "hparams.yaml" for arm in MAIN_ARMS}
    lines = [p.read_text().splitlines(keepends=True) for p in paths.values()]
    diff = list(difflib.unified_diff(lines[0], lines[1], fromfile=str(paths[MAIN_ARMS[0]].relative_to(ROOT)),
                                     tofile=str(paths[MAIN_ARMS[1]].relative_to(ROOT)), n=1))
    summary = {}
    for arm in MAIN_ARMS:
        manifest = json.loads((ROOT / "runs" / arm / "boltz_results_inputs" / "processed" / "manifest.json").read_text())
        records = manifest["records"] if isinstance(manifest, dict) else manifest
        n_templates = sum(1 for r in records if r.get("templates"))
        n_constraints = sum(1 for r in records if any(r.get(k) for k in ("pocket_constraints", "contact_constraints", "constraints")))
        n_affinity = sum(1 for r in records if r.get("affinity"))
        summary[arm] = {"records": len(records), "records_with_templates": n_templates,
                        "records_with_constraints": n_constraints, "records_with_affinity": n_affinity,
                        "templates_dir_files": len(list((ROOT / "runs" / arm / "boltz_results_inputs" / "processed" / "templates").glob("*")))}
    note = ("\n# Note: hparams.yaml carries architecture flags such as use_templates: true, which only\n"
            "# describe the model definition. Whether templates were supplied is recorded per input in\n"
            "# processed/manifest.json; the counts below show that no input had templates, constraints\n"
            "# or affinity requests. hparams.yaml does not record the seed, max_msa_seqs, device or versions.\n")
    (out / "hparams_diff.txt").write_text("".join(diff) + note + json.dumps(summary, indent=2) + "\n")
    return {"differing_lines": [l.rstrip("\n") for l in diff if l[:1] in "+-" and not l.startswith(("+++", "---"))], "manifest": summary}


def run_timing_from_mtimes(out: Path) -> list[dict]:
    """Estimate wall-clock time per main arm from file modification times (seconds); write run_timing_from_mtimes.csv."""
    rows = []
    for arm in MAIN_ARMS:
        base = ROOT / "runs" / arm / "boltz_results_inputs"
        start = (base / "processed" / "manifest.json").stat().st_mtime
        jsons = sorted(base.glob("predictions/*/confidence_*.json"), key=lambda p: p.stat().st_mtime)
        cifs = list(base.glob("predictions/*/*_model_*.cif"))
        first = jsons[0].stat().st_mtime
        last = jsons[-1].stat().st_mtime
        rows.append({"arm": arm,
                     "processed_manifest_mtime": dt.datetime.fromtimestamp(start).isoformat(timespec="seconds"),
                     "first_confidence_json_mtime": dt.datetime.fromtimestamp(first).isoformat(timespec="seconds"),
                     "last_confidence_json_mtime": dt.datetime.fromtimestamp(last).isoformat(timespec="seconds"),
                     "seconds_manifest_to_last_output": round(last - start, 1),
                     "seconds_first_to_last_output": round(last - first, 1),
                     "n_cif": len(cifs), "n_confidence_json": len(jsons),
                     "n_inputs": len({p.parent.name for p in jsons})})
    with (out / "run_timing_from_mtimes.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def file_inventory(out: Path) -> dict:
    """List every predicted CIF and confidence JSON of the main arms with size and sha256; write file_inventory.csv; return counts per arm and kind."""
    rows = []
    for arm in MAIN_ARMS:
        base = ROOT / "runs" / arm / "boltz_results_inputs" / "predictions"
        for p in sorted(base.glob("*/*")):
            if p.suffix in (".cif", ".json"):
                rows.append({"arm": arm, "input": p.parent.name, "file": p.name, "kind": p.suffix[1:],
                             "bytes": p.stat().st_size, "sha256": sha256(p)})
    with (out / "file_inventory.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts.setdefault(r["arm"], {}).setdefault(r["kind"], 0)
        counts[r["arm"]][r["kind"]] += 1
    return counts


def msa_manifest_check(out: Path) -> dict:
    """Recompute sequence counts and sha256 of sampling/msa/*.a3m and compare with sampling/msa_manifest.csv; write msa_manifest_check.csv."""
    manifest = list(csv.DictReader((ROOT / "sampling" / "msa_manifest.csv").open()))
    rows = []
    all_ok = True
    for m in manifest:
        path = ROOT / "sampling" / "msa" / f"{m['protein']}.a3m"
        text = path.read_text()
        n_seq = sum(1 for line in text.splitlines() if line.startswith(">"))
        digest = sha256(path)
        ok = digest == m["sha256"] and str(n_seq) == m["sequence_count"]
        all_ok &= ok
        rows.append({"protein": m["protein"], "source": m["source"], "manifest_sequence_count": m["sequence_count"],
                     "recomputed_sequence_count": n_seq, "manifest_sha256": m["sha256"], "recomputed_sha256": digest,
                     "match": int(ok)})
    with (out / "msa_manifest_check.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sources = {}
    for r in rows:
        sources[r["source"]] = sources.get(r["source"], 0) + 1
    return {"all_match": all_ok, "sources": sources}


def environment_json(out: Path, extra: dict) -> dict:
    """Write environment.json (interpreter, package versions, host, GPU if visible) merged with ``extra``."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    cuda = None
    try:
        import torch  # noqa: WPS433
        cuda = {"torch_cuda_version": torch.version.cuda, "cuda_available_on_this_host": torch.cuda.is_available()}
    except Exception as exc:  # pragma: no cover - torch import may be slow/unavailable
        cuda = {"error": str(exc)}
    smi = run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    env = {
        "collected_at": dt.datetime.now().isoformat(timespec="seconds"),
        "collected_on_host": socket.gethostname(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "cuda": cuda,
        "nvidia_smi_on_collecting_host": smi.strip() if smi else None,
        "gpu_driver_note": ("GPU name and driver version are only visible on the compute node that ran the jobs; "
                            "the compute node is recorded in sacct_jobs.txt. If nvidia_smi_on_collecting_host is null, "
                            "the driver version is not verifiable from this repository."),
        **extra,
    }
    (out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    return env


def grid_provenance(out: Path, jobs: list[str]) -> Path:
    """Grid arms: sacct, timing, .npz MSA depth audit, hparams diffs, subsampled-MSA manifest checks."""
    # 1. SLURM accounting
    fmt = "JobID,JobName%24,Partition,NodeList,Start,End,Elapsed,ExitCode,State,AllocTRES%48,MaxRSS,WorkDir%70"
    sacct_text = run(["sacct", "-j", ",".join(jobs), "--format=" + fmt, "-P"])
    if sacct_text:
        (out / "grid_sacct_jobs.txt").write_text(sacct_text)

    # 2. Per-arm timing, file counts, processed MSA sequence count verification, and hparams diff vs scale15
    ref_hparams = (ROOT / "runs" / "scale15" / "boltz_results_inputs" / "lightning_logs" / "version_0" / "hparams.yaml").read_text().splitlines(keepends=True)
    timing_rows: list[dict] = []
    hparams_diffs: dict[str, list[str]] = {}
    msa_npz_summary: dict[str, dict] = {}

    for arm, seed, msa_depth, step_scale, _, _ in ARM_REGISTRY:
        base = ROOT / "runs" / arm / "boltz_results_inputs"
        if not base.is_dir():
            continue
        manifest_path = base / "processed" / "manifest.json"
        jsons = sorted(base.glob("predictions/*/confidence_*.json"), key=lambda p: p.stat().st_mtime)
        cifs = list(base.glob("predictions/*/*_model_*.cif"))
        start = manifest_path.stat().st_mtime if manifest_path.is_file() else 0.0
        first = jsons[0].stat().st_mtime if jsons else 0.0
        last = jsons[-1].stat().st_mtime if jsons else 0.0

        # Verify processed MSA .npz sequence counts
        npz_paths = sorted((base / "processed" / "msa").glob("*.npz"))
        seq_counts = []
        for npz in npz_paths:
            with np.load(npz, allow_pickle=True) as data:
                seq_counts.append(int(len(data["sequences"])))
        msa_npz_summary[arm] = {
            "n_npz_files": len(npz_paths),
            "expected_msa_depth": msa_depth,
            "min_sequences": min(seq_counts) if seq_counts else None,
            "max_sequences": max(seq_counts) if seq_counts else None,
            "all_match_expected": bool(seq_counts) and all(c == msa_depth for c in seq_counts),
        }

        # Diff hparams.yaml vs scale15
        hp_path = base / "lightning_logs" / "version_0" / "hparams.yaml"
        if hp_path.is_file():
            diff = list(difflib.unified_diff(ref_hparams, hp_path.read_text().splitlines(keepends=True), n=0))
            hparams_diffs[arm] = [l.rstrip("\n") for l in diff if l[:1] in "+-" and not l.startswith(("+++", "---"))]

        timing_rows.append({
            "arm": arm,
            "seed": seed,
            "msa_depth": msa_depth,
            "step_scale": step_scale,
            "processed_manifest_mtime": dt.datetime.fromtimestamp(start).isoformat(timespec="seconds") if start else "",
            "first_confidence_json_mtime": dt.datetime.fromtimestamp(first).isoformat(timespec="seconds") if first else "",
            "last_confidence_json_mtime": dt.datetime.fromtimestamp(last).isoformat(timespec="seconds") if last else "",
            "seconds_manifest_to_last_output": round(last - start, 1) if (start and last) else None,
            "seconds_first_to_last_output": round(last - first, 1) if (first and last) else None,
            "n_cif": len(cifs),
            "n_confidence_json": len(jsons),
            "n_inputs": len({p.parent.name for p in jsons}),
            "npz_msa_seq_count_ok": int(bool(msa_npz_summary[arm]["all_match_expected"])),
        })

    if timing_rows:
        with (out / "grid_run_timing.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(timing_rows[0].keys()))
            w.writeheader()
            w.writerows(timing_rows)

    # 3. Verify subsampled MSA manifests (seed0 & seed1)
    msa_rows: list[dict] = []
    for seed in (0, 1):
        mpath = ROOT / "sampling" / f"msa32_seed{seed}" / "msa_manifest.csv"
        if not mpath.is_file():
            continue
        for m in csv.DictReader(mpath.open()):
            a3m = ROOT / "sampling" / f"msa32_seed{seed}" / "msa" / f"{m['protein']}.a3m"
            n_seq = sum(1 for ln in a3m.read_text().splitlines() if ln.startswith(">"))
            dig = sha256(a3m)
            ok = (dig == m["sha256"]) and (str(n_seq) == m["sequence_count"])
            msa_rows.append({
                "seed": seed,
                "protein": m["protein"],
                "manifest_sequence_count": int(m["sequence_count"]),
                "recomputed_sequence_count": n_seq,
                "manifest_sha256": m["sha256"],
                "recomputed_sha256": dig,
                "match": int(ok),
            })
    if msa_rows:
        with (out / "grid_msa_manifest_check.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(msa_rows[0].keys()))
            w.writeheader()
            w.writerows(msa_rows)

    # 4. Extract GPU model & driver version from captured nvidia-smi files (if present)
    gpu_info: Dict[str, str] = {}
    for p in sorted(out.glob("nvidia_smi_*.txt")):
        txt = p.read_text()
        for line in txt.splitlines():
            if "Driver Version" in line or "H200" in line or "L40" in line:
                gpu_info.setdefault(p.name, "")
                gpu_info[p.name] += line.strip() + " | "

    prov = {
        "collected_at": dt.datetime.now().isoformat(timespec="seconds"),
        "slurm_jobs_queried": list(jobs),
        "sacct_available": sacct_text is not None,
        "arms_found": [r["arm"] for r in timing_rows],
        "hparams_diffs_vs_scale15": hparams_diffs,
        "processed_msa_npz_audit": msa_npz_summary,
        "subsampled_msa_manifests_all_match": all(r["match"] == 1 for r in msa_rows) if msa_rows else False,
        "gpu_driver_captures": gpu_info,
        "timing": timing_rows,
    }
    path = out / "grid_provenance.json"
    path.write_text(json.dumps(prov, indent=2) + "\n")
    print(f"Wrote grid provenance for {len(timing_rows)} arms to {path}")
    return path


def main() -> None:
    """Collect Part 1 (two main arms) and, unless --skip-grid, Part 2 (all grid arms) into --out."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory (do NOT use results/provenance unless refreshing the frozen snapshot)")
    parser.add_argument("--jobs", nargs="*", default=list(DEFAULT_JOBS), help="SLURM job ids of the two-arm inference runs")
    parser.add_argument("--grid-jobs", nargs="*", default=list(DEFAULT_GRID_JOBS), help="SLURM job ids of all grid runs")
    parser.add_argument("--skip-grid", action="store_true", help="only collect Part 1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sacct_text = sacct_jobs(tuple(args.jobs), args.out)
    freeze_env(args.out)
    hp = hparams_diff(args.out)
    timing = run_timing_from_mtimes(args.out)
    counts = file_inventory(args.out)
    msa = msa_manifest_check(args.out)
    env = environment_json(args.out, {"hparams_differing_lines": hp["differing_lines"],
                                      "manifest_summary": hp["manifest"],
                                      "prediction_file_counts": counts,
                                      "msa_manifest": msa,
                                      "run_timing_from_mtimes": timing,
                                      "slurm_jobs_queried": list(args.jobs),
                                      "sacct_available": sacct_text is not None and "not available" not in sacct_text})
    print(json.dumps({k: env[k] for k in ("python_version", "packages", "hparams_differing_lines",
                                           "prediction_file_counts", "msa_manifest")}, indent=2))
    for row in timing:
        print(f"{row['arm']}: {row['seconds_manifest_to_last_output']} s (manifest -> last output), "
              f"{row['n_cif']} CIF / {row['n_confidence_json']} JSON")
    print(f"Wrote provenance to {args.out}")
    if not args.skip_grid:
        grid_provenance(args.out, list(args.grid_jobs))


if __name__ == "__main__":
    main()
