# Formulas Used In The PM2.5 ST-GNN

This document collects the main equations behind the implemented forecasting pipeline. It separates equations that are directly implemented in this repository from graph-preparation details that are only represented by saved input arrays and metadata.

## 1. Notation And Shapes

- $B$: number of examples in a batch.
- $T_{in}=24$: historical hours.
- $T_{out}=24$: forecast hours.
- $N=5$: monitoring stations.
- $F=7$: historical features per station and hour.
- $M=2$: future weather features (temperature and humidity).
- $x_{b,t,i}$: feature vector for batch item $b$, history hour $t$, and station $i$.
- $A_{b,t,i,j}=1$: the stored graph allows a message from source station $i$ to target station $j$ at history hour $t$.

For one example, the principal arrays are $X\in\mathbb{R}^{24\times5\times7}$, $A\in\{0,1\}^{24\times5\times5}$, future weather $M_f\in\mathbb{R}^{24\times5\times2}$, and prediction $\hat{Y}\in\mathbb{R}^{24\times5}$.

## 2. Data Preparation Formulas

### Z-score scaling

PM2.5, temperature, humidity, and wind speed are standardized using training-set statistics:

$$
z = \frac{x-\mu_{train}}{\sigma_{train}}
$$

Here $\mu_{train}$ and $\sigma_{train}$ are the training mean and standard deviation. Target PM2.5 is trained in this standardized space. To report or export a prediction in physical units, the inverse is:

$$
\hat{x}_{PM_{2.5}} = \hat{z}_{PM_{2.5}}\,\sigma_{PM_{2.5},train} + \mu_{PM_{2.5},train}
$$

The resulting unit is micrograms per cubic metre ($\mu\mathrm{g}/\mathrm{m}^3$).

### Circular wind direction

The handoff stores direction $d$ as a fraction of a full turn. It is converted to radians and represented with sine and cosine:

$$
\theta = 2\pi\frac{d}{360},\qquad
x_{dir,sin}=\sin(\theta),\qquad
x_{dir,cos}=\cos(\theta)
$$

This avoids treating directions near 0 and 360 degrees as far apart. The sine and cosine channels are not z-scored by the T0 feature-transform step.

### Missing target mask

Let $m_k=1$ when target entry $k$ is observed and $m_k=0$ when it is missing. The target file keeps missing values as `NaN`; the mask controls whether each entry contributes to training loss and evaluation. Missing labels are not filled in to create ground truth.

## 3. Wind-Directed Graph

The prepared metadata specifies a binary, directed graph using a 45-degree half-angle wind cone. Its saved convention is:

$$
A_{t,i,j}=1\quad\Longrightarrow\quad\text{station }i\text{ may send a message to station }j\text{ at hour }t
$$

The graph is an input to the current training code. `graph_builder.py` converts each nonzero adjacency entry into a PyTorch Geometric source/target edge; it does not compute station bearings or create the wind-cone adjacency. The upstream edge-generation code is not present in the current repository. Therefore, the exact bearing equation and the exact conversion from meteorological wind direction to the cone axis cannot be verified here; only the saved binary graph, its direction convention, and the recorded $\pm45^\circ$ cone are documented.

The optional stale-sensor variant edits only outgoing edges. If source station $i$ has a consecutive raw PM2.5 missing streak $r_{t,i}$ longer than cap $c$, it applies:

$$
A'_{t,i,j}=0\quad\forall j\qquad\text{when }r_{t,i}>c
$$

This changes the saved graph input, not the model's GAT equation. GAT-added self-loops remain available.

## 4. Spatial Graph Attention (GAT)

At each history hour, the GAT transforms station features and aggregates messages only along graph edges. For one attention head, a standard GATConv can be described as:

$$
z_i = W x_i
$$

$$
e_{ij}=\operatorname{LeakyReLU}\!\left(a_s^T z_i+a_t^T z_j\right),\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal{N}^{-}(j)}\exp(e_{kj})}
$$

$$
h'_j=\phi\!\left(\sum_{i\in\mathcal{N}^{-}(j)}\alpha_{ij}z_i\right)
$$

Here $\mathcal{N}^{-}(j)$ is the set of source nodes with edges into target $j$, including the self-loop added by `GATConv`; $\alpha_{ij}$ is a learned, normalized attention weight. The stored adjacency is binary: it decides which messages are permitted, while the learned attention decides their relative influence. No continuous edge feature is passed to `GATConv` in this model.

The first GAT layer uses two 16-channel heads and concatenates them ($16\times2=32$ channels). ELU is applied afterward, followed by dropout. The second layer uses two 16-channel heads and averages them to 16 output channels. The result for the whole history is:

$$
X:(B,24,5,7)\longrightarrow Z:(B,24,5,16)
$$

The model uses ELU after the intermediate graph-convolution layer. GATConv's attention dropout and the explicit inter-layer dropout are both configured from the model dropout setting (default $0.1$).

## 5. Bidirectional LSTM Encoder

The GAT result is reorganized as one sequence per station:

$$
(B,24,5,16)\longrightarrow(B\cdot5,24,16)
$$

For each direction, the LSTM computes input, forget, candidate, and output gates. A standard LSTM description is:

$$
i_t=\sigma(W_i x_t+U_i h_{t-1}+b_i),\qquad
f_t=\sigma(W_f x_t+U_f h_{t-1}+b_f)
$$

$$
g_t=\tanh(W_g x_t+U_g h_{t-1}+b_g),\qquad
o_t=\sigma(W_o x_t+U_o h_{t-1}+b_o)
$$

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad
h_t=o_t\odot\tanh(c_t)
$$

The project uses a bidirectional PyTorch LSTM with hidden size 32 in each direction. The two direction outputs are concatenated, so every history hour has $32+32=64$ encoded values:

$$
E:(B\cdot5,24,64)
$$

The final forward and backward hidden states are concatenated and projected through a learned linear layer plus `tanh` to initialize the 64-value GRU decoder state.

## 6. Temporal Additive Attention

At forecast step $k$, the decoder's current state queries each encoded history hour. The code applies learned linear projections, `tanh`, a scalar score, and softmax:

$$
q_k=W_q s_{k-1},\qquad u_t=W_e e_t
$$

$$
score_{k,t}=v^T\tanh(u_t+q_k),\qquad
\beta_{k,t}=\frac{\exp(score_{k,t})}{\sum_{r=1}^{24}\exp(score_{k,r})}
$$

$$
c_k=\sum_{t=1}^{24}\beta_{k,t}e_t
$$

The weights $\beta_{k,t}$ sum to 1 over the 24 history hours. $c_k$ is a 64-value context vector for that station and forecast step. This attention is over **time for one station**; it is different from GAT attention, which is over **connected stations at one history time**.

When the no-temporal-attention ablation is enabled, this weighted sum is replaced by the simple mean:

$$
c=\frac{1}{24}\sum_{t=1}^{24}e_t
$$

## 7. GRU Forecast Decoder

The initial decoder input is the last observed standardized PM2.5 value. At each forecast step, the code concatenates the previous PM2.5 value and temporal context, projects them to 64 values, and applies `tanh`:

$$
u_k=\tanh\!\left(W_{in}[\tilde y_{k-1};c_k]+b_{in}\right)
$$

PyTorch's GRU updates reset and update gates, a candidate state, and the hidden state. In PyTorch's reset-after-hidden convention:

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

The implementation then computes a one-value feedback signal $\tilde y_k=W_f s_k+b_f$ to seed the next decoder step. This feedback is an **internal input** to the autoregressive loop. It is not the final forecast output. The final PM2.5 value is produced later by the fusion head.

The decoder repeats for all 24 forecast steps, producing a state $s_k\in\mathbb{R}^{64}$ and context $c_k\in\mathbb{R}^{64}$ for each station and step. Optional mask-aware teacher-forcing code exists in the decoder, but the standard training loop calls the model without targets and therefore uses its default ratio of zero.

## 8. Weather Fusion And Final Prediction

For each future hour and station, the two weather features are linearly projected from 2 to 8 values:

$$
w_k=W_m m_k+b_m\in\mathbb{R}^{8}
$$

The fusion vector concatenates decoder state, temporal context, and weather embedding:

$$
f_k=[s_k;c_k;w_k]\in\mathbb{R}^{64+64+8}=\mathbb{R}^{136}
$$

The predictor is a 136-to-64 linear layer, GELU, dropout, and a 64-to-1 linear layer:

$$
\hat z_k=W_2\,\operatorname{Dropout}\!\left(\operatorname{GELU}(W_1 f_k+b_1)\right)+b_2
$$

$$
\operatorname{GELU}(x)=\frac{x}{2}\left[1+\operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right]
$$

During training, dropout independently samples a Bernoulli mask and rescales retained activations (default dropout probability $p=0.1$):

$$
\operatorname{Dropout}(x)=\frac{m\odot x}{1-p},\qquad m_i\sim\operatorname{Bernoulli}(1-p)
$$

At evaluation time dropout is disabled, so the layer returns its input unchanged.

This scalar $\hat z_k$ is the standardized PM2.5 prediction. Stacking 24 steps and five stations gives $\hat Z\in\mathbb{R}^{B\times24\times5}$. Inference reverses PM2.5 scaling to produce `pm25_predicted_ug_m3`. It does not convert the concentration into AQI.

## 9. Training Losses And Missing-Target Handling

### Masked Huber loss (default)

For standardized prediction error $e=\hat z-z$, Huber loss with the configured $\delta=1$ is:

$$
\ell_\delta(e)=
\begin{cases}
\frac{1}{2}e^2,& |e|\le\delta\\
\delta\left(|e|-\frac{1}{2}\delta\right),& |e|>\delta
\end{cases}
$$

The loss averages only observed targets:

$$
L_{Huber}=\frac{\sum_k m_k\,\ell_\delta(\hat z_k-z_k)}{\max(1,\sum_k m_k)}
$$

In code, target NaNs are first replaced with finite zeros, then `torch.where(mask, loss, 0)` excludes them. This avoids the invalid operation `NaN * 0`.

### Masked mean squared error (ablation)

The MSE variant uses the same target mask:

$$
L_{MSE}=\frac{\sum_k m_k(\hat z_k-z_k)^2}{\max(1,\sum_k m_k)}
$$

An all-zero mask returns zero loss in both implementations.

## 10. Parameter Updates And Model Selection

Training uses AdamW with learning rate default $10^{-3}$ in the main training script and weight decay $10^{-4}$. AdamW forms first and second gradient moments:

$$
g_t=\nabla_\theta L_t,\quad
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

After bias correction, the decoupled weight-decay update is:

$$
\theta_t=(1-\eta\lambda)\theta_{t-1}
-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

The implementation clips the total gradient norm to 1 before the optimizer step. For all model gradients collected into vector $g$, global-norm clipping is:

$$
g\leftarrow g\cdot\min\!\left(1,\frac{1}{\lVert g\rVert_2}\right)
$$

If validation loss plateaus, `ReduceLROnPlateau` multiplies the learning rate by 0.5. Early stopping retains the checkpoint with lowest validation loss; the test split is for evaluation, not checkpoint selection.

## 11. Evaluation Metrics

Evaluation uses raw PM2.5 units and only entries where the mask is valid. For valid set $V$ with $n=|V|$ and error $e_k=\hat y_k-y_k$:

$$
MAE=\frac{1}{n}\sum_{k\in V}|e_k|,
\qquad
RMSE=\sqrt{\frac{1}{n}\sum_{k\in V}e_k^2}
$$

The pooled coefficient of determination is:

$$
R^2=1-\frac{\sum_{k\in V}(\hat y_k-y_k)^2}
{\sum_{k\in V}(y_k-\bar y_V)^2}
$$

The evaluator also computes each horizon and each station separately. Station-macro metrics average the five station-level metric values; they are not the same as pooling all valid station/hour entries first.

## 12. Baseline Forecast Formulas

The project compares the network with simple persistence baselines:

- **Last value:** repeat the latest observed PM2.5 at every future horizon, $\hat y_{t+h}=y_t$ for $h=1,\ldots,24$.
- **Same hour yesterday:** copy the history value aligned to each target hour, $\hat y_{t+h}=y_{t+h-24}$ for $h=1,\ldots,24$.
- **Training mean:** predict the mean of observed training targets at every horizon and station.

These are comparison rules, not learned neural networks.

## 13. Optional Monte Carlo Dropout Utility

`src/engine/uq.py` contains a helper intended to repeat inference with dropout enabled. Given $S$ stochastic predictions $\hat y^{(s)}$, it computes:

$$
\bar y=\frac{1}{S}\sum_{s=1}^{S}\hat y^{(s)},\qquad
\widehat{Var}(y)=\frac{1}{S-1}\sum_{s=1}^{S}(\hat y^{(s)}-\bar y)^2
$$

This helper is not called by the standard `scripts/predict.py` path. Its documented input names use the earlier model interface, so it needs an adapter before it can be used directly with the current `WindGatedSTGNN` forward signature. Therefore, the regular forecast output should not be described as including a verified uncertainty estimate.

## 14. Formula And Implementation Boundaries

- **Directly used by the current model:** z-score normalization; sine/cosine wind-direction encoding; PyG GAT attention; bidirectional LSTM; additive temporal attention; PyTorch GRU; linear weather projection and fusion; GELU/dropout; masked Huber loss; AdamW; gradient clipping; validation scheduling/early stopping; masked MAE, RMSE, and $R^2$.
- **Used in an experiment:** masked MSE replaces Huber; stale-sensor rules remove outgoing edges in prepared graph variants.
- **Provided as input, not derived in the training model:** wind-directed binary adjacency matrices. The repository records a 45-degree cone but does not include the upstream code that derives the graph from bearings and wind.
- **Not part of the output calculation:** AQI conversion, a separate weather forecast network, or uncertainty values in the normal prediction CSV.
