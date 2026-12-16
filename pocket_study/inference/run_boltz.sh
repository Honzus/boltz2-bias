#!/bin/bash
#SBATCH --job-name=boltz
#SBATCH --partition=l40s,h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --time=02:30:00
#SBATCH --output=inference/logs/boltz_%j.out
#SBATCH --error=inference/logs/boltz_%j.err
#
# Run Boltz-2 predictions for one benchmark arm (or all eight). GPU needed; see requirements-gpu.txt.
#
# Usage:   inference/run_boltz.sh <arm>|all            (locally)
#          sbatch inference/run_boltz.sh <arm>|all     (SLURM; run from the repo root;
#                                                      inference/logs/ already exists)
#          DRY_RUN=1 inference/run_boltz.sh all        (print the boltz commands, run nothing;
#                                                      needs neither boltz nor a GPU)
# Arms:    scale15 scale12 msa32_scale15 msa32_scale12
#          seed1_msa256_scale15 seed1_msa256_scale12 seed1_msa32_scale15 seed1_msa32_scale12
#          (name = [seed1_][msa32_]scale<15|12>: seed 0 unless "seed1_", full 256-sequence
#           MSA unless "msa32_", step_scale 1.5 for scale15 / 1.2 for scale12)
# Env:     BOLTZ=<path to boltz executable> (default: boltz on PATH)
# Output:  runs/<arm>/ (Boltz predictions; score them with `make score`), logs in inference/logs/.
set -euo pipefail

ARMS=(scale15 scale12 msa32_scale15 msa32_scale12
      seed1_msa256_scale15 seed1_msa256_scale12 seed1_msa32_scale15 seed1_msa32_scale12)

# Repo root: parent of this script's directory; under sbatch the script is a spooled copy, so
# fall back to the directory sbatch was run from.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd || true)"
if [[ ! -d "$root/sampling" ]]; then root="${SLURM_SUBMIT_DIR:-$PWD}"; fi
cd "$root"

BOLTZ="${BOLTZ:-boltz}"

run_arm() {
  local arm="$1" seed=0 inputs=sampling/inputs scale
  case "$arm" in
    scale15|scale12|msa32_scale15|msa32_scale12|seed1_msa256_scale15|seed1_msa256_scale12|seed1_msa32_scale15|seed1_msa32_scale12) ;;
    *) echo "unknown arm: $arm (expected one of: ${ARMS[*]} or all)" >&2; exit 2 ;;
  esac
  [[ "$arm" == seed1_* ]] && seed=1
  case "$arm" in
    msa32_*)       inputs=sampling/msa32_seed0/inputs ;;
    seed1_msa32_*) inputs=sampling/msa32_seed1/inputs ;;
  esac
  case "$arm" in
    *scale15) scale=1.5 ;;
    *scale12) scale=1.2 ;;
  esac
  local cmd=("$BOLTZ" predict "$inputs" --model boltz2 --out_dir "runs/$arm" --seed "$seed"
             --diffusion_samples 5 --step_scale "$scale" --sampling_steps 200 --recycling_steps 3
             --max_msa_seqs 256 --max_parallel_samples 1)
  if [[ -n "${DRY_RUN:-}" ]]; then
    printf '%q ' "${cmd[@]}"; printf '\n'
    return
  fi
  echo "=== Running $arm (seed $seed, step_scale $scale, inputs $inputs) at $(date -Iseconds) ==="
  "${cmd[@]}"
}

[[ $# -eq 1 ]] || { sed -n '/^# Usage/,/^# Output/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

if [[ -z "${DRY_RUN:-}" ]]; then
  mkdir -p inference/logs
  echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Iseconds) ==="
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
fi

if [[ "$1" == all ]]; then
  for arm in "${ARMS[@]}"; do run_arm "$arm"; done
else
  run_arm "$1"
fi
