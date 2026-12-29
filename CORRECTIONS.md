# Corrections to the IJCNN 2026 paper

These corrections apply to:

> Panda, S. K., Jones, T. R., Shahzad, M., Ellis, A.-L. and Lawrence, B. N. (2026). Physics-Guided Multi-Task Learning
> for Subgrid Scale Turbulence Parameterization: A Comparative Study of Physics Integration Strategies. IJCNN 2026.
> [doi:10.1109/IJCNN69854.2026.11728747](https://doi.org/10.1109/IJCNN69854.2026.11728747)

and to the archive of its data and models, [doi:10.5281/zenodo.19487076](https://doi.org/10.5281/zenodo.19487076).

Published on 25 December 2026. Updated on 29 December 2026: the staged Q3 has now been trained with the ResMLP and the TabTransformer too
(Section 2).

**In short**

- **Q1 is not a separate design.** It is a second training of the Ri-conditioned design. The difference between the
  two in the paper is a difference between two training runs.
- **Q3 was not trained in stages** as the paper describes.
- **One row of Table II is mislabelled.** The row "Baseline/Ri" holds the scores of the Ri-conditioned networks only.
- **Several training settings are misreported** (Section 4 below).
- **The scores themselves stand.** What changes is the description of the networks behind them, and the conclusions
  that the paper drew from comparing Ri-Cond, Q1 and Q3.
- **Both designs have since been trained** with the connections (Ri-Cond) and the sequence (Q3) that the paper describes,
  for all three architectures.
  The code and the scores are in [`corrections/`](corrections/README.md).

## 1. Q1 and the Ri-conditioned design are the same network

**What the paper says.** The Ri-conditioned design feeds the predicted Richardson number to the two coefficient heads
only, and Q1 extends it to the regime head (Table I, Figure 1b and 1c, Section III-B).

**What was trained.** In both, the predicted Richardson number goes to the viscosity, diffusivity and regime heads.
This can be seen in `RichardsonConditionedHeads` (`src/ml_sgs/models/ri_conditioned.py`) and `Q1_PredictionHeads`
(`src/ml_sgs/training/train_q1_models.py`). The two have the same layers and the same number of parameters (442,374
for the MLP), and were trained with the same data, loss, settings and seeds.

**Why the scores differ.** The two sets of runs start from the same weights but separate within the first epoch,
because the two scripts add the terms of the loss in a different order. Early stopping then ended them at different
points: the MLPs with uncertainty weighting ran for 300, 300 and 71 epochs (Ri-Cond) and 74, 127 and 39 epochs (Q1).

**What this changes**

- The low ARM score of Q1-MLP (viscosity R² of 0.119, against 0.670 for Ri-MLP) is not evidence against conditioning
  every head. The statements that selective conditioning outperforms universal conditioning are withdrawn (Sections
  IV-B and V-A).
- The "error cascading" failure mode (Section V-B) is withdrawn. In both networks the regime head is an output that
  the coefficient heads never read, so errors cannot reach the coefficients through it.
- The study compares five configurations, not six. One of them was trained twice.
- The gain of Ri-MLP over Baseline-MLP on active ARM turbulence (0.432 against 0.167, reported as 158% in the
  abstract, Table V and Sections I, IV-D, V-A, V-C and VI) is correct for the two networks evaluated, but it did not
  hold when the design was trained again. The gain over Q4-MLP (Sections IV-B and IV-D) has the same limit. All seeds
  have since been evaluated:

| Viscosity R², active ARM turbulence, MLP with uncertainty weighting | Seed 42 | Seed 123 | Seed 456 |
|---|---|---|---|
| Baseline | -0.040 | **0.167** | 0.150 |
| Q4 | 0.368 | 0.479 | **0.392** |
| Ri-conditioned, first training (Ri-Cond) | **0.432** | 0.432 | 0.286 |
| Ri-conditioned, second training (Q1) | **-0.610** | 0.063 | -0.354 |
| Ri-coef: Ri to the coefficient heads only, as the paper describes Ri-Cond | 0.513 | 0.462 | 0.293 |

Bold marks the networks evaluated in the paper. For the design that feeds Ri to every head (Ri-Cond and Q1), neither
gain should be read as an established property.

**The design that the paper describes.** Ri-Cond as described, with Ri fed to the coefficient heads only, had not been
trained for the paper. It has been trained since, as Ri-coef, for the three backbones, the three task weightings and
three seeds. Two results:

- For the MLP with uncertainty weighting, all three networks score above all three Baseline networks on active ARM
  turbulence. This holds for the weights of the lowest validation loss, which the paper uses for Tables III to VI.
  With the weights of the last epoch the two ranges overlap. The scores also overlap with those of Q4.
- No difference from the design that feeds Ri to every head is detectable, by a rule that was fixed before the
  training. The data therefore do not show that the regime head should be left out.

Q1 needs no new training: the networks that the paper calls Q1 are what it describes, Ri fed to every head.

## 2. Q3 was not trained in stages

**What the paper says.** Q3 has the architecture of Q2 and is trained in sequence: the Richardson head is trained and
frozen, then the regime head, then the coefficient heads (Table I, Section III-B).

**What was trained.** The procedure depended on the task weighting. In no case were the three stages run with a
backbone that learns.

| Task weighting | Procedure | Parts that kept their random starting weights |
|---|---|---|
| Uncertainty (the published Q3 networks) and DWA | One stage. The Richardson and regime heads were frozen before training began; the backbone and the coefficient heads were trained together on all losses. | Richardson head, regime head |
| Manual (equal weights) | Three stages, as described, but only the heads were trained. | Shared backbone |

The method `set_stage(3)` in `src/ml_sgs/training/train_q3_models.py` freezes both upstream heads. For uncertainty
weighting and DWA, the training driver (`task_weight_optimization_q2_q3.py`, in `scripts.zip` of the archive) called
it once, before the first epoch.

**What this changes**

- Q3-MLP still has the highest scores on RCE (viscosity R² of 0.811), but this is not a result of staged training
  (Section IV-B). The recommendation of "regime-aware staged conditioning" for in-distribution performance (Section
  V-A) is withdrawn.
- The low scores of Q3 with manual weighting (Section IV-A, Table II) belong to networks with an untrained backbone.
  They are not evidence that staged training needs learned task weights.
- In Table II, the Q3 rows compare two training procedures as well as different task weightings.

**A cascade trained in stages.** We have since trained the Q3 design with uncertainty weighting in the three stages that
the paper describes, with a backbone that learns throughout (50, 50 and 200 epochs, three seeds), for all three
architectures:

| Viscosity R², seeds 42 / 123 / 456 | RCE, full domain | ARM, active turbulence |
|---|---|---|
| **MLP** | | |
| Q2, trained jointly | 0.766 / 0.772 / 0.772 | 0.513 / 0.044 / 0.504 |
| Q3, as trained for the paper | 0.809 / 0.808 / 0.811 | -0.381 / -1.586 / 0.308 |
| Q3, trained in stages | 0.742 / 0.740 / 0.738 | -0.399 / -1.623 / -0.213 |
| **ResMLP** | | |
| Q2, trained jointly | 0.761 / 0.760 / 0.764 | -17.520 / -29.134 / -10.106 |
| Q3, as trained for the paper | 0.777 / 0.777 / 0.786 | -6.835 / -2.851 / -3.221 |
| Q3, trained in stages | 0.687 / 0.689 / 0.673 | -0.768 / -0.732 / -6.240 |
| **TabTransformer** | | |
| Q2, trained jointly | 0.660 / 0.653 / 0.692 | 0.355 / 0.252 / 0.394 |
| Q3, as trained for the paper | 0.609 / 0.652 / 0.660 | 0.232 / 0.021 / -1.387 |
| Q3, trained in stages | 0.695 / 0.699 / 0.690 | 0.238 / 0.270 / -0.192 |

The staged networks were compared with Q2 by a rule fixed before the training: a difference counts only if all three
networks of one kind lie above, or all three below, those of the other, with both sets of weights (lowest validation
loss and last epoch).

- **RCE:** the staged MLPs and ResMLPs score lower than Q2. For the TabTransformer no difference is detectable.
- **ARM, active turbulence:** the staged MLPs score lower than Q2. For the TabTransformer no difference is detectable.
  The staged ResMLPs are less far off than Q2, but every ResMLP score is below zero, so none of these networks is usable
  there.
- Training in stages therefore brought no usable gain with any architecture. The staged ResMLPs were still improving when
  their last stage ended, so longer training could reduce their difference on RCE.

## 3. Table II: the row "Baseline/Ri"

**What the paper says.** The Baseline and the Ri-conditioned design have identical test-split results, because the
conditioning affects inference only (Section IV-A, Table II).

**What is correct.** They are different networks: the predicted Richardson number enters the heads during training as
well. The row holds the scores of the Ri-conditioned networks. The viscosity R² of the Baseline networks on the same
test split is (mean of three seeds):

| Task weighting | Baseline-MLP | Ri-conditioned MLP (Table II) | Baseline-ResMLP | Ri-conditioned ResMLP (Table II) |
|---|---|---|---|---|
| Manual | 0.637 | 0.626 | 0.711 | 0.708 |
| Uncertainty | 0.845 | 0.835 | 0.878 | 0.869 |
| DWA | 0.524 | 0.601 | 0.290 | 0.300 |

Uncertainty weighting remains the best scheme for both designs. The full-domain scores of the Baseline (Tables III to
VI) are those of the Baseline networks.

## 4. Training settings and network sizes

The paper reports settings that differ from those stored in the published checkpoints and from the code.

| | Paper (Sections III-C and III-D) | Used for the networks |
|---|---|---|
| Weight decay (AdamW) | 0.3 | 0.00001 (0.3 is the dropout rate of the MLP and the ResMLP) |
| Learning-rate schedule | Cosine annealing | Halved after 10 epochs without a lower validation loss |
| Early stopping | 30 epochs without improvement | 20 epochs without improvement |
| Normalisation in the MLP | Batch normalisation | None |
| TabTransformer | 4 attention heads, 64-dimensional embeddings | 8 attention heads, 32-dimensional embeddings |
| Prediction heads | Identical for all architectures | Two hidden layers (128, 64), except for the Baseline ResMLP and TabTransformer, which have one (128) |
| Parameters, MLP | 453K | 441,990 (Baseline) to 442,886 (Q2, Q3); 359,426 (Q4) |
| Parameters, ResMLP | 679K | 674,822 (Baseline) to 708,358 (Q2, Q3); 608,514 (Q4) |
| Parameters, TabTransformer | 943K | 936,902 (Baseline) to 970,438 (Q2, Q3); 493,762 (Q4) |

No reported score depends on this table. It matters to anyone who rebuilds the networks from the text of the paper.

## What is not affected

- The archived data, checkpoints and predictions, and the scores computed from them.
- The connections between the heads of the Baseline, Q2 and Q4 designs, which are as Table I describes.
- The finding that uncertainty weighting gives the highest test-split scores for the coefficients in every
  configuration.
- The comparison of the MLP, ResMLP and TabTransformer networks in Table IV.

## Changes in this repository

- **Added:** [`corrections/`](corrections/README.md), with the training scripts and scores of Ri-coef and of the
  staged Q3. The code of the paper stays as it was, apart from comments and docstrings, so that its networks can still
  be rebuilt.
- **Added:** three of the original drivers that apply the task weighting. They were in `scripts.zip` of the archive
  but missing here.
- **Corrected:** the documentation described Q1 to Q4 as separate models for four stability quadrants, with samples
  routed between them. They are four network configurations, and each is trained on all samples.

## Contact

Sambit Kumar Panda, University of Reading, <s.panda@pgr.reading.ac.uk>. Please open an issue for questions about these
corrections.
