# Model Architecture

## Overview

The framework implements three neural network **backbone architectures**, each
available in two **conditioning variants** and four further **configurations (Q1–Q4)**,
giving 3 × (2 + 4) = **18 trained model configurations** in total.

---

## Backbone Architectures

### MLP

A three-hidden-layer feedforward network with ReLU activations and dropout.

```
Input (54)  →  Linear(256)  →  ReLU  →  Dropout(0.3)
            →  Linear(512)  →  ReLU  →  Dropout(0.3)
            →  Linear(256)  →  ReLU  →  Dropout(0.3)
            →  Prediction heads
```

### ResMLP

Residual MLP with layer normalisation.

```
Input (54)  →  Linear(256)  →  ReLU
            →  ResidualBlock × 4   (256 → 256, LayerNorm)
            →  Prediction heads
```

Each `ResidualBlock` applies `LayerNorm(x + layers(x))`.

### TabTransformer

Attention-based architecture treating each input feature as a token.

```
Input (54)  →  FeatureEmbedding: (54, 1) → (54, 32)
            →  TransformerBlock × 4
            →  Flatten → (54 × 32 = 1728)
            →  Prediction heads
```

---

## Prediction Heads

All architectures share a common four-head output structure:

| Head         | Input dim    | Output dim | Task                               |
|--------------|-------------|------------|-------------------------------------|
| `visc_head`  | 256 (+1 Ri) | 1          | SGS eddy viscosity coefficient      |
| `diff_head`  | 256 (+1 Ri) | 1          | SGS eddy diffusivity coefficient    |
| `ri_head`    | 256          | 1          | Richardson number (auxiliary)       |
| `regime_head`| 256 (+1 Ri) | 3          | Stability regime (stable/neutral/unstable) |

---

## Conditioning Variants

### Baseline (no physics conditioning)

All four heads receive the same backbone features independently.

```
backbone_features → visc_head  → ŷ_visc
                 → diff_head  → ŷ_diff
                 → ri_head    → ŷ_Ri
                 → regime_head→ ŷ_regime
```

### Richardson-Number Cascade Conditioning

The Richardson number is predicted **first** and then concatenated to the
backbone features before the coefficient and regime heads, enforcing a physically
motivated information flow.

```
backbone_features → ri_head         → ŷ_Ri
[backbone; ŷ_Ri]  → visc_head       → ŷ_visc
[backbone; ŷ_Ri]  → diff_head       → ŷ_diff
[backbone; ŷ_Ri]  → regime_head     → ŷ_regime
```

The coefficient head input dimension increases by 1 (from 256 to 257).

---

## Configurations Q1–Q4

Each configuration is one network trained on all samples.

| Configuration | Coefficient heads receive | Regime head receives | Note |
|---|---|---|---|
| Q1 | [backbone; ŷ_Ri] | [backbone; ŷ_Ri] | The Ri-conditioned design, trained a second time |
| Q2 | [backbone; ŷ_regime] | [backbone; ŷ_Ri] | All parts trained together |
| Q3 | [backbone; ŷ_regime] | [backbone; ŷ_Ri] | Layers of Q2, different training procedure |
| Q4 | backbone | (none) | Coefficient heads only |

ŷ_regime stands for the three class scores before the softmax. See
[CORRECTIONS.md](../CORRECTIONS.md) for Q1 and for how Q3 was trained.

---

## Parameter Counts

| Configuration | MLP | ResMLP | TabTransformer |
|---|---|---|---|
| Baseline | 441,990 | 674,822 | 936,902 |
| Ri-conditioned, Q1 | 442,374 | 707,846 | 969,926 |
| Q2, Q3 | 442,886 | 708,358 | 970,438 |
| Q4 | 359,426 | 608,514 | 493,762 |

Feeding Ri to three heads adds 384 parameters (one input × 128 neurons × 3 heads). The Baseline ResMLP and TabTransformer are
smaller by a further 32,640 because their heads have one hidden layer instead of two.
