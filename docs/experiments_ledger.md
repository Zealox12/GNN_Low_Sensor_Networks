# FYP Architecture Experiment Ledger (Phase 2+)
*Note: Legacy Phase 1 runs (Oct 11, commit `a787b83`, 125,688 cells, pooled MAE 7.12 vs. 6.40 no-graph) are archived in `docs/phase1_legacy_summary.md` and excluded below due to non-comparable sample counts and missing R² metrics.*

| Run ID | Commit / Date | Data Variant | Pipeline Changes (Person 1 & 3) | Val MAE (μg/m³) | Val Spatial Med R² | Val Temporal Med R² | Status / Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-01** | `4181bc0` (Oct 24) | Dataset A | Phase 2 Baseline WDDSTG-Net (Raw PM2.5, Oracle Weather) | 5.92 | 0.401 | -0.007 | Replaced by log1p |
| **EXP-02** | `4181bc0` (Oct 24) | Dataset B | + `log1p` Target Transform (Oracle Weather) | 5.38 | 0.469 | 0.038 | Replaced by Dataset C |
| **EXP-03** | `4181bc0` (Oct 24) | Dataset C | + IQR Clipping (`196.4 μg/m³`) + `log1p` (Oracle Weather) | 5.35 | 0.476 | 0.054 | Replaced by EXP-04 |
| **EXP-04** | `fb390f5` (Oct 24) | Dataset C | + Weather-LSTM Sub-network (Predicted Weather) | 5.09 | 0.544 | 0.127 | Current Best Full Model |
| **EXP-05** | `9a18524` (Oct 24) | Dataset C | No-Graph Ablation (GAT Bypassed, Oracle Weather) | 5.06 | 0.556 | 0.232 | **Proved forward-fill toxicity** |
| **EXP-06** | *Pending* | **Dataset D** | Zero-Filled Missing Nodes + Masked Loss (`M_mask`) | *Pending* | *Pending* | *Pending* | Testing zero-fill graph recovery |
| **EXP-07** | *Pending* | **Dataset F** | + Diurnal Time Embeddings (`Asia/Karachi`) + Strbad Residual Head | *Pending* | *Pending* | *Pending* | Testing temporal $R^2$ fix |