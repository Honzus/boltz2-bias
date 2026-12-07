# Run the same experiment for every protein

Activate an environment with Boltz 2.2.1 (Python 3.11) and change into the unzipped pocket_benchmark folder. The 45 prepared inputs cover 15 exact protein sequences under three conditions each. All inputs for one protein refer to the same saved alignment. The included alignments use up to 256 unique sequences, including the query.

Use the same device, software version and seed for both arms. Five diffusion samples in a call use different random draws. Run once at step scale 1.5 and once at 1.2. Both arms use 200 denoising steps, three recycles, seed 0, no templates and inference potentials off. Save each run in a fresh, separate directory. Boltz sorts the models within each input by confidence. Rank zero is the highest-confidence sample.

```bash
boltz predict sampling/inputs --model boltz2 --out_dir runs/scale15 --seed 0 --diffusion_samples 5 --step_scale 1.5 --sampling_steps 200 --recycling_steps 3 --max_msa_seqs 256 --max_parallel_samples 1
python scripts/score_samples.py runs/scale15 scores_scale15.csv --arm scale15

boltz predict sampling/inputs --model boltz2 --out_dir runs/scale12 --seed 0 --diffusion_samples 5 --step_scale 1.2 --sampling_steps 200 --recycling_steps 3 --max_msa_seqs 256 --max_parallel_samples 1
python scripts/score_samples.py runs/scale12 scores_scale12.csv --arm scale12
```

On an Apple Silicon CPU replace the first two words of each inference command with `python scripts/cpu_predict.py predict --accelerator cpu --no_kernels`. On day 1 time a complete three-state protein on your hardware to check the budget. A separate directory containing copies of just that protein’s three YAMLs can be used for timing. The plan yields 225 samples per setting and 450 overall. If compute forces a smaller budget, agree on the same reduction for **both** settings and **all 45** inputs before examining results; pass the matching count to the scorer with `--expected`.

## Read the scores

- **Pocket error** is the RMSD in Å between a predicted pocket and its own experimental pocket. Coordinates are protein Cα atoms after superposing a separate core. An error up to and including 2 Å counts as accurate. The same definition applies to apo, A and B.
- **Did sampling find it?** For each of the 45 inputs and each setting, count how many of five models are accurate and whether any one is accurate. The best of five by measured error is a retrospective upper bound. Save this separately from all usable selection methods.
- **Could we pick it?** For each input and setting, choose the highest Boltz confidence score. For the 30 bound inputs also try highest ligand ipTM and lowest held-out ML risk (sampling/pocket_warning.md). Score the selected samples against their crystals. Report selected accurate pockets out of 15 apo and out of 30 bound inputs. Keep the candidate pools identical across selectors.
- **Did we avoid the single-shape bias?** For each protein and selector, pair the selected A and B models. Count proteins where both prefer their own holo reference, and those where both are nearer the same holo reference. A swap or a tie counts as neither. In the score CSV, 'nearer_holo' gives A or B for each bound sample. Accurate pocket geometry and choosing the nearer of two shapes are different outcomes.
- Build one table with one row per setting and selector. Include the experimental-reference upper bound as a separate summary. Compare the paired outcomes protein by protein. With 15 selected proteins, the highest observed fraction describes this benchmark.

The crystal-derived columns (all RMSDs, wrong_pocket and nearer_holo) are labels or evaluation scores only. The scorer works on the pilot too. Running `python scripts/score_samples.py baseline/models pilot_check.csv --arm pilot --expected 1` is optional; the ready-made values are in baseline/pilot_scores.csv.
