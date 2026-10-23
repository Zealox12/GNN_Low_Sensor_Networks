# ST-GNN Training Methodology

![Training methodology diagram showing the chronological split, batch inputs, masked Huber training, optimizer/scheduler loop, checkpoint selection, and test evaluation](TRAINING_METHODOLOGY.png)

This diagram summarizes the **main model training defaults** from `scripts/train_model.py` and `src/engine/training.py`. Values can be changed with command-line options.

## Main defaults

| Setting | Value | Role |
|---|---:|---|
| Maximum epochs | 60 | Maximum full passes over the training windows; early stopping may end training sooner. |
| Batch size | 16 | Number of windows processed together. |
| Data order | Chronological, no shuffle | Preserves the prepared temporal ordering. |
| Loss | Masked Huber, $\delta=1$ | Measures standardized PM2.5 prediction error on observed targets only. |
| Optimizer | AdamW | Updates model parameters using the training gradients. |
| Learning rate | 0.001 | Initial AdamW step size. |
| Weight decay | 0.0001 | AdamW regularization setting. |
| Gradient clipping | Global norm 1.0 | Limits unusually large gradient updates. |
| LR scheduler | Reduce on validation plateau | Multiplies LR by 0.5 after 3 epochs without validation improvement. |
| Early stopping | Patience 10 | Stops after 10 consecutive epochs without a new best validation loss. |
| Random seed | 42 | Seeds Python, NumPy, and PyTorch for repeatability. |

The Huber point loss for standardized error $e=\hat z-z$ is:

$$
\ell_\delta(e)=
\begin{cases}
\frac{1}{2}e^2,& |e|\leq\delta\\
\delta\left(|e|-\frac{1}{2}\delta\right),& |e|>\delta
\end{cases}
$$

The training loss averages only observed target cells. Missing target values remain excluded by the mask:

$$
L=\frac{\sum_k m_k\ell_\delta(\hat z_k-z_k)}{\max(1,\sum_k m_k)}
$$

For every epoch the code trains on the training split, measures masked Huber on validation, updates the learning-rate scheduler, and saves a new checkpoint only when validation loss improves. After training it restores the best validation checkpoint. The test split is evaluated afterward and is not used to select the checkpoint.

The default CLI can be overridden, for example:

```powershell
python scripts/train_model.py --epochs 60 --batch-size 16 --patience 10 --learning-rate 1e-3 --device auto
```

**Ablation note:** `scripts/run_ablations.py` has separate defaults (25 epochs, batch size 32, patience 7). The diagram above is specifically for the main training script, not those ablation defaults.

Regenerate the diagram from the repository root:

```powershell
python scripts/plot_training_methodology.py
```
