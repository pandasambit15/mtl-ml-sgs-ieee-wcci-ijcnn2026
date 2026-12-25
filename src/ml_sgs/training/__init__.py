"""
ml_sgs.training
===============

Training loops and utilities for all model variants.

Scripts (intended to be run directly or imported)
-------------------------------------------------
train_baseline          – Baseline MLP (UnifiedSGSCoefficientNetwork)
train_resmlp            – Residual MLP baseline
train_tab_transformer   – TabTransformer baseline
train_ri_conditioned    – Richardson-conditioned variants (MLP/ResMLP/TabTransformer)
train_q1_models         – Q1: the Ri-conditioned design, trained a second time
train_q2_models         – Q2: regime cascade, trained jointly
train_q3_models         – Q3: layers of Q2, see CORRECTIONS.md for the training
train_q4_models         – Q4: coefficient heads only
"""
