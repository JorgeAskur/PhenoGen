# G70 final run (rep 4 held out): does a generated plant grow like the real one?

Held out: rep 4 of 20 genotypes (100 generated sequences, seeds 0-4). Trained on reps 1-3. Yardstick: 60 pairs of training plants of the same genotype. **bold** = passes. Real sibling: a training plant in place of the generated one, against the same held-out plant (the bar's reference; * = generated at or under it).

| stage | trait | real pair | generated | real sibling |
|---|---|---|---|---|
| early | top attachment (cm) | 3.1 | **3.04** | **2.68** |
| early | leaf count | 1.0 | **1.00** * | **1.00** |
| early | leaf length (cm) | 1.8 | 2.05 | 1.88 |
| early | droop (°) | 11.6 | 13.01 * | 13.02 |
| early | leaf angle (°) | 3.9 | 4.93 | 4.34 |
| early | leaf width (cm) | 0.4 | **0.36** * | 0.45 |
| mid | top attachment (cm) | 6.4 | **6.12** | **5.68** |
| mid | leaf count | 1.0 | **1.00** * | **1.00** |
| mid | leaf length (cm) | 2.8 | **2.58** | **2.55** |
| mid | droop (°) | 11.2 | 12.58 | 12.31 |
| mid | leaf angle (°) | 4.1 | **3.43** * | **3.61** |
| mid | leaf width (cm) | 0.7 | **0.52** * | **0.63** |
| late | top attachment (cm) | 11.4 | **10.15** | **7.75** |
| late | leaf count | 1.0 | 1.50 | **1.00** |
| late | leaf length (cm) | 3.2 | 3.56 * | 3.96 |
| late | droop (°) | 13.5 | 13.92 | **12.88** |
| late | leaf angle (°) | 4.4 | **3.88** | **3.70** |
| late | leaf width (cm) | 0.7 | **0.59** * | **0.60** |

Passes: 11/18 (a real sibling: 12); generated at or under the real sibling: 8/18

Leaves broken (share of visible leaves): generated vs the held-out real plants as measured (confirmed, kept broken; the real share is shrunk toward the stage mean as in the model). The measured share is a lower bound (most short hanging ends are missed); the generator uses 1.31538x it.

| stage | real held-out | generated |
|---|---|---|
| early | 0.0% | 0.0% |
| mid | 0.0% | 0.0% |
| late | 0.0% | 0.0% |

Breaks per plant by genotype: confirmed on the held-out real plant (measured, a lower bound) vs generated (mean over seeds, all leaves broken by its last day); factor: the genotype's break-rate multiplier from its training plants

| genotype | real held-out | generated | factor |
|---|---|---|---|
| B104 | 0 | 0.0 | 0.66 |
| B65 | 0 | 0.0 | 0.39 |
| B73 | 0 | 0.0 | 1.02 |
| CML247 | 0 | 0.0 | 1.74 |
| DK8 | 0 | 0.0 | 0.51 |
| EP1 | 0 | 0.0 | 2.65 |
| F196 | 0 | 0.0 | 0.76 |
| F7 | 0 | 0.0 | 0.91 |
| HP301 | 0 | 0.0 | 1.53 |
| Mo17 | 0 | 0.0 | 0.96 |
| NC310 | 0 | 0.0 | 0.36 |
| PH207 | 0 | 0.0 | 0.52 |
| PHT73 | 0 | 0.0 | 1.86 |
| R227 | 0 | 0.0 | 1.80 |
| R229 | 0 | 0.0 | 1.17 |
| T146 | 0 | 0.0 | 0.15 |
| T234 | 0 | 0.0 | 0.57 |
| T9 | 0 | 0.0 | 0.38 |
| VA59 | 0 | 0.0 | 0.64 |
| W117HT | 0 | 0.0 | 1.00 |
