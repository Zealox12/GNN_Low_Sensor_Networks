# How The Bi-LSTM Works In This Model

![Actual GAT input sequence, Bi-LSTM output, two reading directions, cell gates, and GRU initialization](BILSTM_WORKING.png)

This figure uses real activations from the saved checkpoint, the first training example, and station S1. The heatmaps show learned features, not raw pollution values. Their purpose is to show the sequence shape and how the representation changes.

## 1. What Enters The Bi-LSTM

The GAT processes the station network separately at every history hour. For each station it produces 16 spatial features. The Bi-LSTM does not receive the graph itself; it receives each station's 24-hour sequence of those GAT features.

Before the sequence is passed to the LSTM, the model changes the tensor layout:

$$
(B,24,5,16)\longrightarrow(B\cdot5,24,16)
$$

This means the LSTM processes each station as a separate sequence. The learned LSTM weights are shared across stations, while GAT has already handled station-to-station message passing.

## 2. Why It Is Bidirectional

The forward LSTM reads the observed history from hour 1 to hour 24. The backward LSTM reads that same observed history from hour 24 to hour 1. At each history hour, the model joins the forward and backward representations.

“Backward” does **not** mean the model sees the future PM2.5 target. Both directions operate only on the 24 input hours. The following 24 target hours are not supplied as input during normal training or inference.

## 3. What One LSTM Cell Computes

At time $t$, an LSTM receives the current input $x_t$, previous hidden state $h_{t-1}$, and previous memory cell $c_{t-1}$. The gates use sigmoid to produce values between 0 and 1:

$$
i_t=\sigma(W_i x_t+U_i h_{t-1}+b_i),\qquad
f_t=\sigma(W_f x_t+U_f h_{t-1}+b_f)
$$

- **Forget gate $f_t$:** how much previous memory to keep.
- **Input gate $i_t$:** how much new information to write.

The cell proposes new content $g_t$, then updates its memory and exposed hidden state:

$$
g_t=\tanh(W_g x_t+U_g h_{t-1}+b_g),\qquad
o_t=\sigma(W_o x_t+U_o h_{t-1}+b_o)
$$

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad
h_t=o_t\odot\tanh(c_t)
$$

- **Candidate $g_t$:** possible new memory content.
- **Output gate $o_t$:** how much of the updated memory to expose as the hidden state.

The forward and backward LSTMs each use hidden size 32 in this project.

## 4. What Comes Out

At every history hour, the forward LSTM supplies 32 values and the backward LSTM supplies another 32. The model concatenates them:

$$
e_t=[h_t^{\rightarrow};h_t^{\leftarrow}]\in\mathbb{R}^{64}
$$

For all stations and history times:

$$
(B\cdot5,24,16)\xrightarrow{\mathrm{Bi\text{-}LSTM}}(B\cdot5,24,64)
$$

The 64 values per hour are learned summaries of the station's spatial-feature history. They are not PM2.5 predictions. The decoder's temporal attention later compares the 24 encoded hours to decide which ones matter for each forecast step.

## 5. How It Initializes The GRU

The LSTM also returns its final hidden state from each direction. The model joins these 32-value states and projects the resulting 64 values through a learned linear layer and `tanh`:

$$
s_0=\tanh\!\left(W_0[h_{final}^{\rightarrow};h_{final}^{\leftarrow}]+b_0\right)
\in\mathbb{R}^{64}
$$

This becomes the starting hidden state of the GRU decoder. The Bi-LSTM therefore provides both a sequence of 24 encoded history vectors for temporal attention and an initial summary state for forecasting.

## The Main Point

GAT asks **which connected stations matter at each observed hour?** The Bi-LSTM asks **what patterns occurred over this station's 24-hour history?** Its two directions give each historical hour a 64-value summary that the temporal attention and GRU use to build the forecast.

Regenerate the activation figure from the repository root:

```powershell
python scripts/plot_bilstm_flow.py
```

The script accepts `--sample-index` and `--station-index` to visualize another prepared training example or station.