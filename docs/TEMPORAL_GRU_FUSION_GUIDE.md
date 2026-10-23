# Temporal Attention, GRU, And Weather Fusion

![Actual temporal-attention weights, one GRU forecast step, weather fusion, and output scaling](TEMPORAL_GRU_FUSION.png)

This figure uses the saved checkpoint and the first training example for S1. The heatmap is the actual temporal-attention matrix: each row is one forecast step $k$, each column is one history hour $t$, and the weights in every row sum to 1. The GRU and fusion panels show the exact dimensions and equations used by the implementation.

## 1. Temporal Attention Looks Back At History

After the Bi-LSTM, one station has 24 encoded history vectors $e_t\in\mathbb{R}^{64}$. The GRU's previous hidden state $s_{k-1}\in\mathbb{R}^{64}$ queries those vectors for forecast step $k$.

The model projects both into a 32-value attention space:

$$
q_k=W_qs_{k-1},\qquad u_t=W_ee_t
$$

It scores each hour, normalizes the scores across the **24 history hours**, and uses the weights to form a 64-value context:

$$
score_{k,t}=v^T\tanh(u_t+q_k),\qquad
\beta_{k,t}=\frac{\exp(score_{k,t})}{\sum_{r=1}^{24}\exp(score_{k,r})}
$$

$$
c_k=\sum_{t=1}^{24}\beta_{k,t}e_t\in\mathbb{R}^{64}
$$

The attention map is not a forecast. It visualizes which encoded history hours the decoder uses to form $c_k$ at each step. This is temporal attention: unlike GAT, it compares **hours for one station**, not stations in a graph.

## 2. GRU Produces One Forecast Step At A Time

The Bi-LSTM's two final 32-value states are joined and projected to make the initial 64-value GRU hidden state $s_0$. For each forecast step, the GRU receives the previous PM2.5 scalar and the 64-value temporal context. Together they have 65 values, which a learned projection maps to the GRU's 64-value input:

$$
u_k=\tanh\!\left(W_p[\tilde y_{k-1};c_k]+b_p\right)\in\mathbb{R}^{64}
$$

The GRU then calculates its reset gate, update gate, candidate, and new hidden state. The following equations use PyTorch's reset-after-hidden convention:

$$
r_k=\sigma(W_{ir}u_k+b_{ir}+W_{hr}s_{k-1}+b_{hr})
$$

$$
z_k=\sigma(W_{iz}u_k+b_{iz}+W_{hz}s_{k-1}+b_{hz})
$$

$$
n_k=\tanh\!\left(W_{in}u_k+b_{in}+r_k\odot(W_{hn}s_{k-1}+b_{hn})\right)
$$

$$
s_k=(1-z_k)\odot n_k+z_k\odot s_{k-1}
$$

- The **reset gate** controls how much previous state contributes to the candidate.
- The **update gate** controls how much the new candidate replaces the previous state.
- The new state $s_k$ carries decoder information to the next forecast step.

The implementation applies a learned `Linear(64, 1)` layer to $s_k$ to make the next internal feedback value:

$$
\tilde y_k=W_fs_k+b_f
$$

This feedback scalar is **not** the published PM2.5 prediction. It is used as the previous-value input for step $k+1$. The normal training path uses teacher-forcing ratio zero. The GRU repeats for 24 forecast steps and returns a 64-value state $s_k$ and a 64-value context $c_k$ for each station and step.

## 3. Future Weather Fusion Makes The PM2.5 Estimate

At each future hour and station, future temperature and humidity form a two-value vector $m_k$. A learned linear layer projects it to eight values:

$$
w_k=W_mm_k+b_m\in\mathbb{R}^{8}
$$

The fusion layer joins that weather embedding with the 64-value GRU state and 64-value history context:

$$
f_k=[s_k;c_k;w_k]\in\mathbb{R}^{64+64+8}=\mathbb{R}^{136}
$$

The prediction head is `Linear(136,64) -> GELU -> Dropout(0.1) -> Linear(64,1)`:

$$
\hat z_k=W_2\,\operatorname{Dropout}\!\left(\operatorname{GELU}(W_1f_k+b_1)\right)+b_2
$$

$\hat z_k$ is the standardized PM2.5 estimate for one station at one forecast hour. Stacking the 24 hours and five stations gives $\hat Z\in\mathbb{R}^{B\times24\times5}$.

Inference converts the standardized result to concentration units:

$$
\widehat{PM}_{2.5}=\hat z_k\,\sigma_{PM_{2.5},train}+\mu_{PM_{2.5},train}
$$

The result is PM2.5 in $\mu\mathrm{g}/\mathrm{m}^3$, not an AQI score or an uncertainty interval. The project supplies future weather to this module; this model does not contain a separate weather-forecasting LSTM.

## Verify And Regenerate

From the project root:

```powershell
python scripts/plot_temporal_gru_fusion.py
```

The script extracts the temporal-attention matrix from the saved checkpoint, replays the decoder equations, and checks that the replayed prediction matches the model's regular forward pass before writing the image.