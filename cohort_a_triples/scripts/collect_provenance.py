"""Collect run provenance for the 450-prediction experiment into results/provenance/.

Everything written here is derived from artifacts that exist outside the narrative
documents: SLURM accounting, the Boltz output directories, the saved alignments and
the Python environment. Nothing is copied from REPORT.md.

Outputs (all under --out, default results/provenance):
  sacct_jobs.txt             SLURM accounting rows for the inference jobs
  pip_freeze.txt             frozen package list of the inference/analysis environment
  hparams_diff.txt           unified diff of the two Boltz hparams.yaml files + manifest summary
  run_timing_from_mtimes.csv wall-clock per arm estimated from file modification times
  file_inventory.csv         every predicted CIF and confidence JSON with sha256
  msa_manifest_check.csv     recomputed sha256 / sequence counts vs sampling/msa_manifest.csv
  environment.json           interpreter, package versions, host, GPU driver (if visible)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOBS = ("329931", "329935")
ARMS = ("scale15", "scale12")
PACKAGES = ("boltz", "torch", "gemmi", "scikit-learn", "scipy", "numpy", "pandas", "rdkit",
            "biopython", "joblib", "pyyaml", "requests", "pytorch-lightning")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], timeout: int = 60) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def sacct_jobs(job_ids: tuple[str, ...], out: Path) -> str | None:
    fmt = "JobID,JobName%24,Partition,NodeList,Start,End,Elapsed,ExitCode,State,AllocTRES%48,MaxRSS,WorkDir%70"
    text = run(["sacct", "-j", ",".join(job_ids), "--format=" + fmt, "-P"])
    if text is None:
        text = "sacct not available on this host\n"
    (out / "sacct_jobs.txt").write_text(text)
    return text


def freeze_env(out: Path) -> None:
    text = run(["uv", "pip", "freeze", "--python", sys.executable], timeout=120)
    if not text:
        dists = sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower())
        text = "".join(f"{d.metadata['Name']}=={d.version}\n" for d in dists)
    (out / "pip_freeze.txt").write_text(text)


def hparams_diff(out: Path) -> dict:
    paths = {arm: ROOT / "runs" / arm / "boltz_results_inputs" / "lightning_logs" / "version_0" / "hparams.yaml" for arm in ARMS}
    lines = [p.read_text().splitlines(keepends=True) for p in paths.values()]
    diff = list(difflib.unified_diff(lines[0], lines[1], fromfile=str(paths[ARMS[0]].relative_to(ROOT)),
                                     tofile=str(paths[ARMS[1]].relative_to(ROOT)), n=1))
    summary = {}
    for arm in ARMS:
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
    rows = []
    for arm in ARMS:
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
    rows = []
    for arm in ARMS:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "provenance")
    parser.add_argument("--jobs", nargs="*", default=list(DEFAULT_JOBS), help="SLURM job ids of the inference runs")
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


if __name__ == "__main__":
    main()
