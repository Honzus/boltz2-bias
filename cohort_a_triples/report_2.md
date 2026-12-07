# Can an AI Predict How a Protein Changes Shape When a Drug Changes?

*A clear, self-contained guide to our Boltz-2 Protein Pocket Benchmark—written for readers outside biology and machine learning.*

---

## Why This Question Matters

Most medicines work like tiny molecular keys. Inside your body, **proteins** are microscopic machines folded into intricate three-dimensional shapes. Each protein has a small cavity called a **binding pocket** where a drug molecule sits.

In school textbooks, proteins and drugs are often described as a rigid "lock and key." In real biology, however, many binding pockets behave more like a **flexible leather glove**: the pocket actually reshapes itself depending on whether it is empty, holding Drug A, or holding Drug B.

Modern artificial intelligence models—such as **Boltz-2**—can now predict the 3D shape of a protein and a drug together in seconds. If these predictions are trustworthy, scientists can design new medicines far faster. But there is a catch: **when you swap Drug A for Drug B, does the AI actually reshape the binding pocket the way nature does, or does it stubbornly keep drawing the same familiar shape?**

This report answers that question carefully, explains what happened when we tested Boltz-2 across 450 fresh predictions, and examines whether a simple warning system can tell us when *not* to trust an AI-predicted pocket.

---

## 1. A Two-Minute Plain-English Glossary

Before looking at any results, here is every technical term you will see in this report, explained simply:

- **Protein & Binding Pocket:** A protein is a long chain of chemical building blocks folded into a 3D machine. Its *binding pocket* is the small hollow where a drug attaches.
- **Ligand:** The scientific word for the small drug-like molecule sitting inside the binding pocket.
- **Apo vs. Holo:** **Apo** means the empty pocket (no drug present). **Holo A** and **Holo B** mean the exact same protein bound to Ligand A or Ligand B.
- **Crystal Structure (The Answer Key):** A real-world 3D measurement of a protein obtained in a laboratory using X-ray experiments and stored in the public Protein Data Bank (PDB). We use crystal structures strictly as our **ground-truth answer key** to grade the AI.
- **Ångström (Å) & Pocket Error:** An **Ångström** is an atomic ruler—about the width of a single hydrogen atom (one ten-billionth of a meter). To measure **pocket error**, we first line up the rigid, unchanging body (the *core*) of the predicted protein onto the real crystal, and then measure the average 3D distance (**RMSD**) between the predicted pocket backbone and the real pocket backbone. In this study, a pocket error of **2.0 Å or less** counts as **accurate**; anything above **2.0 Å** is an **error**.
- **Boltz-2 & Diffusion Sampling (`step_scale`):** Boltz-2 creates 3D structures by starting from random atomic "static" and gradually sharpening it into a molecule—much like an artist turning a blurry cloud of pencil marks into a crisp drawing. Because each run starts from different random noise, we can ask Boltz-2 for **5 separate sketches (samples)** of the same protein. The setting **`step_scale`** acts like a focus dial: **`1.5`** (the sharper setting) pulls sketches tightly toward the AI's favorite answer; **`1.2`** (the softer setting) relaxes that pull so the AI explores more diverse shapes.
- **Confidence Scores:** Along with every 3D sketch, Boltz-2 reports its own self-graded confidence:
  - **Overall confidence (`confidence_score`):** How confident the AI feels about the whole predicted structure (0 to 1).
  - **Drug-contact confidence (`ligand_iptm`):** How confident it feels specifically about how the drug touches the protein (0 to 1).
  - **Local pocket confidence (`pLDDT`):** How confident it feels about the individual protein building blocks sitting right next to the drug (0 to 100).
- **Usable Selector vs. Crystal Oracle (Upper Bound):** When the AI gives us 5 sketches, a **usable selector** picks one using *only* information available at prediction time (no answer key!). By contrast, a **crystal oracle** cheats by peeking at the laboratory answer key to pick the closest of the 5 sketches. The oracle is **not** a usable method—it tells us the *best possible ceiling* (whether the AI ever drew the right shape at all).
- **Leave-One-Protein-Out Testing:** A strict exam for our machine-learning warning system. Because we have 15 proteins, we train the warning system on 14 proteins and test it on the 1 remaining protein it has **never seen before**, repeating 15 times so every protein gets a completely fair out-of-sample test.

---

## 2. The Puzzle That Started This Study

To test whether Boltz-2 adapts to different drugs, we assembled a focused benchmark of **15 shape-shifting proteins**. Here is how the dataset was built:

> *"We first collected experimental protein–ligand structures and ran an initial prediction benchmark. After consultation with our instructor, we simplified the design to one fixed sequence and three structures per protein. We kept four proteins from our original work. Our instructor helped mine the Protein Data Bank for eleven more. We then compared the empty pocket (apo), the pocket with ligand A and the same pocket with ligand B for each of the 15 proteins."*

Every one of these 15 proteins has **3 real crystal structures** (`apo`, `A`, and `B`—**45 crystals total**), all sharing the exact same protein sequence. In every case, nature moves the binding pocket by **at least 2.0 Å** between the empty state and Ligand A, and by **at least 2.0 Å** again between Ligand A and Ligand B.

### The Dramatic Pilot Clue: Aurora A
Consider **Aurora A**, an important cancer-related enzyme. In laboratory crystals, switching from Ligand A to Ligand B (two nearly identical compounds that differ by just one fluorine atom!) causes the binding pocket to swing by a massive **9.7 Å**.

Yet when we ran an initial single-sketch pilot test on all 15 proteins, Boltz-2 drew Aurora A's two drug-bound pockets only **0.9 Å** apart—getting Ligand A right (`0.84 Å` error) while missing Ligand B by **9.4 Å**. Across the whole 15-protein pilot:
- **13 out of 15 proteins** placed both Ligand A and Ligand B predictions closer to the *same* experimental pocket.
- Only **2 proteins** (GluA2 and Renin) leaned toward the right crystal for both drugs.

We call this habit of locking onto one familiar pocket conformation **single-structure bias**.

*(Why run a brand-new experiment? Our initial pilot combined 11 older archived predictions with 34 newer runs that used slightly different settings. Good science requires putting every protein on an identical, fair playing field—so all conclusions below come strictly from our fresh, controlled runs.)*

---

## 3. Our Controlled Experiment: Two Simple Questions

Whenever an AI misses a protein shape, a scientist must separate **two very different problems**:

1. **A Failure of Imagination (Sampling):** Does the AI *never* generate the alternate pocket shape, even if we ask for 5 sketches and soften its focus dial (`step_scale`)?
2. **A Failure of Judgment (Selection & Warning):** Does the AI *sometimes* sketch the right shape among its 5 tries, while its self-grading score fails to pick it—or fails to warn us that the pocket is wrong?

To separate these cleanly, we generated **450 fresh predictions** on the exact same NVIDIA H200 GPU with identical software (`Boltz 2.2.1`), identical random seed, and identical evolutionary sequence alignments:

$$\text{15 proteins} \times \text{3 states (empty, A, B)} \times \text{2 settings (1.5 and 1.2)} \times \text{5 sketches} = \mathbf{450\text{ predictions}}$$

Every single job finished with zero technical errors.

---

## 4. What Happened When the AI Sketched Five Times?

![Figure 1. Multi-Sample Pocket Recovery and Two-Ligand State Discrimination](results/figures/fig1_master_comparison.png)

Figure 1 tells the core story at a glance. On the left (**Panel A**) is how many of the 30 drug-bound pockets were drawn accurately (within 2.0 Å of their real crystal). On the right (**Panel B**) is how many of the 15 proteins successfully leaned toward the right crystal for *both* drugs (teal), collapsed both drugs toward the *same* crystal (red), or actually swapped the two shapes backwards (purple).

Here is the compact summary of the main contenders:

| Setting & How We Chose 1 of 5 Sketches | Empty Pockets Right (out of 15) | Drug-Bound Pockets Right (out of 30) | Both Drugs Match Own Crystal (out of 15) | Typical Bound Error (Median) |
|---|---:|---:|---:|---:|
| **Sharp (`1.5`) · Boltz top confidence** | 8 | 16 | 3 | 1.85 Å |
| **Soft (`1.2`) · Boltz top confidence** | 9 | 16 | 2 | 1.65 Å |
| **Soft (`1.2`) · Highest drug-contact score (`ligand_iptm`)** | — | **18** | **3** | **1.08 Å** |
| **Soft (`1.2`) · Lowest ML warning risk** | — | 16 | **3** | 1.65 Å |
| *Answer-key ceiling: Soft (`1.2`) Crystal Oracle* | *11* | *20* | *5* | *0.99 Å* |

### Three Clear Lessons From These Results

**1. Single-structure bias does not disappear with five sketches.**  
Using Boltz's default top-confidence pick, only **3 of 15** proteins at `step_scale = 1.5` (GluA2, TrkB, Renin) and **2 of 15** at `step_scale = 1.2` (GluA2, TrkB) place both drugs nearer their own crystal. Ten to twelve proteins still collapse onto one preferred shape—and two proteins (`FGFR1` at `1.5`, and `MAP4K4` in both settings) actually **swap** the two drug shapes backwards!

**2. Failures of imagination outnumber failures of judgment.**  
Look at Figure 2 below. Each horizontal barbell connects the AI's top-confidence sketch (open diamond) to its best sketch out of 5 (filled dot).
- **Teal:** Already accurate on the #1 sketch.
- **Orange (Selection Miss):** At least one of the 5 sketches crossed inside the 2.0 Å target zone, but the #1 confidence pick missed it (only **4 out of 30** bound cases in each arm!).
- **Red (Sampling Miss):** *All five* sketches stayed outside 2.0 Å (**10 out of 30** bound cases in each arm—9 of them failing across *both* settings, including Aurora A's Ligand B stuck above 9.2 Å).

![Figure 2. Per-Protein Sampling vs. Selection Landscape](results/figures/fig2_protein_landscape.png)

In plain terms: even a magical selector that always picked the best sketch could only lift drug-bound accuracy from **16/30 to 20/30** and two-drug discrimination to **5/15**. The main bottleneck is that Boltz-2 simply never explores the missing pocket shape for a third of these cases.

**3. Softening the focus dial (`1.2`) brings a classic exploration–precision trade-off.**  
Turning `step_scale` down from `1.5` to `1.2` did exactly what theory predicts: it widened conformational diversity by **38%** (average disagreement among the 5 sketches jumped from `0.97 Å` to `1.34 Å`, rising in `12` of `15` proteins; $p = 0.026$ before, and $p = 0.10$ after, correcting for the four comparisons we tested. Measured instead against the rigid protein core and including the empty-pocket sketches, diversity rises in `13` of `15` proteins, $p = 0.007$, so the direction is solid even if the exact size is not). That extra exploration unlocked two previously missed empty pockets under the oracle (`9 → 11 / 15`) and enabled **highest drug-contact confidence (`ligand_iptm`)** to pick **18 / 30** accurate drug-bound pockets—cutting the typical pocket error down to **1.08 Å** (the strongest observed usable result in our study). However, with only 15 proteins, those modest 2-case accuracy gains are **within statistical noise** ($p = 0.50$), and across all 150 bound sketches the average error rate rose slightly from `43.3%` to `45.3%`. More exploration reliably widens diversity and uncovers a few hidden gems, while slightly increasing scatter elsewhere.

*(A subtle measuring lesson: in **Tankyrase 2**, both drug predictions at `1.5` technically pass the 2.0 Å accuracy bar—1.99 Å and 0.31 Å—yet both still sit much closer to crystal B because crystals A and B are only 2.06 Å apart. Being close to a crystal and genuinely distinguishing two conformations are two different questions.)*

---

## 5. Can a Simple Warning Light Catch Wrong Pockets Before We Trust Them?

Even if an AI gets a pocket wrong, it is still enormously useful if a **warning light** flashes *"Careful—do not trust this pocket!"*

Using the **300 drug-bound predictions** (133 of which were true errors above 2.0 Å), we built a deliberately simple, transparent risk classifier (**regularized logistic regression**). To keep the test 100% honest, the classifier was **never allowed to touch any crystal structure**—it saw only **four prediction-time clues**:

1. **Overall confidence** (`confidence_score`)
2. **Drug-contact confidence** (`ligand_iptm`)
3. **Local pocket confidence** (average `pLDDT` of the protein atoms touching the predicted drug)
4. **Ensemble disagreement** (how much each sketch's pocket disagrees with its 4 sibling sketches, measured after lining up the rest of the protein)

We evaluated the warning model using strict **Leave-One-Protein-Out** testing—always predicting risk on a protein that the model had never seen during training.

### Comparing Warnings at Equal Human Effort
Imagine a scientist who has time to double-check only the **2 riskiest predictions out of 10** for each protein and setting (a fixed budget of **60 warnings** across the whole study; because some proteins have zero errors, a perfect crystal oracle could catch at most **47** real errors within those 60 warnings).

![Figure 3. Pocket-Error Warning Performance and Learned Feature Weights](results/figures/fig3_warning_evaluation.png)

| Warning Method (Flagging Top 2 Riskiest of 10 per Protein) | Real Errors Caught (out of 60 warnings) | False Alarms | Overall Ranking Score (AUROC; 0.50 = coin flip, 1.00 = perfect) |
|---|---:|---:|---:|
| **Our 4-Feature ML Warning (Leave-One-Protein-Out)** | **31** | 29 | 0.743 |
| **Boltz Overall Confidence alone (lowest)** | **31** | 29 | **0.811** |
| **Drug-Contact Confidence alone (`ligand_iptm`)** | 25 | 35 | 0.527 |
| **Local Pocket Confidence alone (`pLDDT`)** | 24 | 36 | 0.714 |

### An Honest Scientific Verdict
Look closely at Figure 3—it teaches two wonderfully clear lessons:

1. **Our warning model ties Boltz's overall confidence at equal effort (`31 vs. 31`), and directionally beats both `ligand_iptm` and local pocket confidence alone—but Boltz's single overall confidence score wins on global ranking (`0.811` vs. `0.743`, protein-clustered 95% CI on the gap `[+0.017, +0.125]`).** Why? Two reasons: first, global AUROC is heavily driven by comparing *across different proteins*, whereas **inside individual proteins** our ML warning and Boltz overall confidence are virtually tied (`0.607` vs. `0.607`). Second, Panel B shows what the logistic regression learned: **overall confidence** carries almost all the predictive power (average weight `-1.47`), **peer disagreement** adds a sensible secondary signal (`+0.24`), and **drug-contact confidence (`ligand_iptm`)** has near-zero global usefulness (`AUROC = 0.527`) because Boltz cheerfully awards `ligand_iptm ≈ 0.98` even when the pocket backbone is completely wrong—in fact, in **GluN1 (`GRIN1_B`)**, 6 of 10 sketches physically collide the drug into the wrong pocket wall (`1.4–1.8 Å` atomic clashes!) while still getting `ligand_iptm = 0.93–0.98`! Because local pocket confidence and overall confidence move closely together ($r = +0.80$), combining all four clues on just 14 training proteins adds mild noise rather than beating overall confidence globally.
2. **When used to pick 1 of 5 sketches**, our warning model tied Boltz's top confidence on binary accuracy (`16/30` in both arms), and changed one two-drug outcome on `step_scale = 1.2` by rescuing **Renin** (lifting `both own` from `2/15` to `3/15`). We do not count this as a win: Boltz's top pick for Renin's Ligand B sits `1.321 Å` from crystal A and `1.329 Å` from crystal B, a difference of less than one hundredth of an Ångström, so whether the baseline is scored as "wrong crystal" or as a tie depends on a rounding choice.

In science, discovering that a clean baseline holds its own against a learned model under strict held-out testing is just as valuable as beating it—because it reveals *why* the problem is hard.

---

## 6. Three Stories That Explain the Whole Benchmark

![Figure 4. Why Uncertainty Warnings Have a Ceiling: Confident Collapse vs. Peer Consensus](results/figures/fig4_confident_collapse_cases.png)

Figure 4 plots all 300 drug-bound predictions—overall confidence on the left, sketch-to-sketch disagreement on the right—and highlights three unforgettable real cases from our experiment:

### Story 1: The Confident Echo Chamber (*Hsp90α, PYL2, CK2α, and Aurora A*)
Look inside the shaded pink zones at the top-right of Panel A and top-left of Panel B. In **Hsp90α (Ligand B)**, all ten sketches across both settings miss the real binding pocket by **3.2–3.3 Å** (collapsing onto the Ligand A shape instead). Yet Boltz-2 gives itself an overall confidence of **0.92–0.94**, a drug-contact score of **0.995**, a local pocket confidence of **97.4–97.8 out of 100**, and in the softer `1.2` setting all five sketches agree within **0.4–0.5 Å** (measured against the rigid protein core, the five sketches agree to within `0.14–0.24 Å` in both settings)! PYL2 and CK2α behave the same way. Aurora A's Ligand B is a different kind of failure: all ten sketches are wrong by more than 9 Å, yet they are *not* tightly clustered (sketch-to-sketch disagreement `0.8–1.2 Å`, local pocket confidence `82–89`), so it is a confident miss rather than an echo chamber.

**The lesson:** Asking an AI for five sketches measures whether the AI is *indecisive*—not whether it has a *blind spot*. If all five students in a room memorized the same wrong formula, they will all agree with 100% confidence and all get the answer wrong. No internal uncertainty score can detect this kind of **confident consensus collapse**.

### Story 2: When Peer Consensus Saves the Day (*Renin at `step_scale = 1.2`*)
Look at the blue callout in Panel B. For **Renin (Ligand B)**, Boltz's highest-confidence sketch (`rank 0`) happened to be a lone outlier sitting **1.23 Å** away from its four sibling sketches—and leaning toward the wrong crystal (`A`). Meanwhile, the other four sketches agreed tightly with each other (`0.24 Å` apart) right inside the true `B` pocket (`0.47–0.73 Å` error). Our warning model penalized the lone outlier and switched to the second-ranked sketch (`0.61 Å` error), which clearly sits in the B pocket. (One honest footnote: the outlier itself was almost exactly halfway between the two crystals—`1.321 Å` from A versus `1.329 Å` from B—so the baseline's "wrong crystal" verdict is a coin-flip, and the rescue is best read as an illustration of peer consensus rather than a measured improvement.)

### Story 3: When the Right Answer Gets Outvoted (*p38α / MAPK14 at `step_scale = 1.5`*)
Look at the orange callout in Panel B. For **p38α (Ligand A)**, Boltz-2 *did* imagine the true pocket shape in two of its five sketches (`0.66 Å` and `0.98 Å` error!). Unfortunately, the other three sketches fell into the wrong `B` pocket (`2.9–3.2 Å` error). Because the correct sketches were a 2-to-3 minority, they looked like the "disagreeing outliers" (`1.74 Å` peer RMSD vs. `1.19 Å` for the wrong majority)—so both confidence and consensus threw away the right answer.

---

## 7. Honest Scope and Big-Picture Takeaway

Four closing caveats keep our conclusions scientifically honest:

- **These 15 proteins are deliberately tough—and mostly kinases.** They were selected specifically because their pockets move by at least 2.0 Å when ligands change, and **9 of the 15** belong to a single protein family (**protein kinases**, which share up to about 40% sequence identity with one another). These results describe how Boltz-2 behaves on challenging shape-shifting pockets (especially kinases), not on easy rigid proteins where a single shape is already correct.
- **Almost every test crystal (44 of 45) predated Boltz-2's training cutoff.** Every X-ray structure except one (`EGFR` Ligand B) was released before Boltz-2's June 2023 training cutoff. That makes the single-structure collapse *even more striking*—Boltz-2 collapsed on 12–13 proteins even though both bound shapes were almost certainly in its training data—while reminding us that the 2–3 successes cannot be treated as proof of generalizing to brand-new, unseen drug families.
- **Small-sample honesty ($N = 15$ proteins):** With 15 independent proteins, Boltz confidence's global AUROC advantage is the one comparison whose confidence interval excludes zero; the `+38%` wider diversity at `step_scale = 1.2` is consistent in direction (12–13 of 15 proteins) but does not survive a correction for the four comparisons we ran; and 1- or 2-case differences (`18/30` vs. `16/30`, or rescuing Renin) are encouraging leads rather than statistically proven wins.
- **What will it take to truly solve single-structure bias?** Drawing 5 sketches at a softer diffusion dial (`step_scale = 1.2`) and ranking by `ligand_iptm` gives a modest observed boost (up to **18/30** bound accuracy and **1.08 Å** median error), and Boltz's overall confidence catches roughly two-thirds of the errors that are catchable at a fixed review budget. Yet overcoming deep mode collapse—where all five sketches lock confidently onto the wrong pocket (even causing atomic clashes in `GRIN1_B`!)—cannot be solved by self-confidence or peer agreement alone. Future BioML methods will need **external physical or evolutionary signals** (such as atomic-clash/energy scoring, altered sequence alignments, or physics-guided sampling) to push the AI out of its favorite basin.

> **One-sentence takeaway:** On 15 shape-shifting proteins, Boltz-2's biggest limitation is not indecisiveness—it is **overconfident single-structure bias**, where five nearly identical, high-confidence sketches can all lock onto the same wrong binding pocket.
