# Model Steps 1–7: How Data Becomes A Forecast

This guide follows one example through the current `WindGatedSTGNN`. Each step explains what comes in, what the component computes, and what comes out. The formulas describe the implemented model; for the separate upstream creation of wind graph edges, see the note in Step 2.

![Detailed model flow and tensor sizes](MODEL_DATA_FLOW.png)

For a close-up of binary edges and GAT message weights, see [GAT_MESSAGE_GUIDE.md](GAT_MESSAGE_GUIDE.md). For the real station map and edge directions, see [STATION_MAP_AND_EDGES.md](STATION_MAP_AND_EDGES.md).

## Notation

- $B$: number of examples in one batch.
- $N=5$: number of stations.
- $T_{in}=24$: historical hours.
- $T_{out}=24$: forecast hours.
- $F=7$: historical features per station and hour.
- $D_m=2$: future weather features (temperature and humidity).
- $x_{b,t,i}$: feature vector for station $i$, history hour $t$, example $b$.
- $A_{b,t,i,j}$: binary edge from source station $i$ to target station $j$.

## 1. Prepare The Inputs

### What goes in

| Input | One-example shape | Meaning |
|---|---:|---|
| Historical features $X$ | $(24,5,7)$ | 24 past hours, five stations, seven feature values. |
| Wind graphs $A$ | $(24,5,5)$ | One directed binary graph for each past hour. |
| Future weather $M$ | $(24,5,2)$ | Temperature and humidity for each forecast hour and station. |
| Training targets $Y$ | $(24,5)$ | Observed PM2.5 for the 24 forecast hours; used to calculate training loss. |
| Target mask $Q$ | $(24,5)$ | 1 for an observed target, 0 where a target is missing. |

The seven historical feature channels are standardized PM2.5, standardized temperature, standardized relative humidity, standardized wind speed, wind-direction sine, wind-direction cosine, and the imputation flag. The target and mask are labels, not inputs at normal inference time.

### Standardizing numeric features

For PM2.5 and the standardized weather values, training-set statistics are used:

$$
z=\frac{x-\mu_{train}}{\sigma_{train}}
$$

This keeps the scales manageable for neural-network training. The model predicts PM2.5 in this standardized space; Step 7 converts it back to $\mu\mathrm{g}/\mathrm{m}^3$.

### Encoding wind direction

Direction is circular, so the preprocessing represents it with two values rather than one degree number. If the handoff direction is $d$ degrees:

$$
\theta=2\pi\frac{d}{360},\qquad
x_{sin}=\sin(\theta),\qquad x_{cos}=\cos(\theta)
$$

This makes directions near 0° and 360° numerically close.

**Output of Step 1:** $X$ has shape $(B,24,5,7)$ when batched. It contains no missing values; an imputation flag marks filled input values.

## 2. Supply A Wind-Directed Graph For Each History Hour

Each station is a node. A nonzero adjacency entry means an information connection is permitted:

$$
A_{b,t,i,j}=1\quad\Longrightarrow\quad
\text{source }i\text{ may send a message to target }j
$$

Here, 1 means “edge exists” and 0 means “edge absent.” It does **not** mean that a 1 has strength 1 or that a 0 has strength 0. The matrix is a yes/no mask. GAT learns attention strengths separately in Step 3.

The project data metadata records a 45° half-angle wind cone. The training program loads `Wind_Graphs.npy`, and `graph_builder.py` converts every nonzero cell into a PyTorch Geometric source/target pair. The upstream code that computes station bearings and creates the wind-cone graph is not present here, so the exact bearing formula and wind “from/toward” convention cannot be confirmed from this repository.

For a batch, the model treats every `(example, history hour)` as a separate graph. It offsets each graph's five node IDs so edges cannot connect separate examples or hours. PyG adds a self-loop to each station inside each GAT layer; those self-loops are not stored in the adjacency matrix.

**Output of Step 2:** $A$ has shape $(B,24,5,5)$ and describes the permitted station-to-station messages for every history hour.

## 3. GAT: Exchange Information Across Stations

GAT means Graph Attention Network. It operates **across stations at one hour**. An edge carries a transformed feature vector, not a physical parcel of pollution. GAT uses the graph to select allowed senders, then learns how much each sender should contribute to a target.

For one attention head and an allowed edge $i\to j$:

$$
z_i=W x_i
$$

$$
e_{ij}=\operatorname{LeakyReLU}(a_s^Tz_i+a_t^Tz_j),\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal{N}^{-}(j)}\exp(e_{kj})}
$$

$$
h'_j=\phi\!\left(\sum_{i\in\mathcal{N}^{-}(j)}\alpha_{ij}z_i\right)
$$

- $W$ transforms station features into a learned representation $z_i$.
- $e_{ij}$ is a learned compatibility score between source and target.
- Softmax turns allowed incoming-edge scores into attention weights $\alpha_{ij}$ that sum to 1 for target $j$ and head.
- The target sums the transformed source vectors, weighted by those coefficients.

The implementation applies two graph-attention layers independently at each of the 24 history hours:

| Part | Width change | What happens |
|---|---:|---|
| GAT layer 1 | 7 → 32 | Two 16-value heads are concatenated. |
| ELU + dropout | 32 → 32 | Adds nonlinearity; dropout is used during training. |
| GAT layer 2 | 32 → 16 | Two 16-value heads are averaged. |

Thus:

$$
(B,24,5,7)\xrightarrow{\mathrm{GAT\ per\ hour}}(B,24,5,16)
$$

These 16 values are spatial features, not the PM2.5 forecast. The next step reads them over time. The GAT attention can be returned for inspection; the actual first-hour S1 example is pictured in [GAT_MESSAGE_FLOW.png](GAT_MESSAGE_FLOW.png).

## 4. Bi-LSTM: Read Each Station's 24-Hour History

After GAT, the code rearranges the data so each station is one sequence:

$$
(B,24,5,16)\longrightarrow(B\cdot5,24,16)
$$

The bidirectional LSTM reads the known 24 hours in two directions: earlier-to-later and later-to-earlier. It does not read the future target labels. For each direction, an LSTM computes gates that choose what to keep, write, and expose:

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

In this project each direction has hidden size 32. The forward and backward outputs are joined, giving 64 values per station and history hour:

$$
(B\cdot5,24,16)\xrightarrow{\mathrm{Bi\text{-}LSTM}}(B\cdot5,24,64)
$$

![Actual Bi-LSTM input and output feature sequences with both processing directions](BILSTM_WORKING.png)

See [BILSTM_GUIDE.md](BILSTM_GUIDE.md) for a detailed explanation of the gates and the GRU initialization.

The final forward and backward hidden states are joined and projected to initialize the GRU's 64-value hidden state.

## 5. Temporal Attention: Choose Useful Past Hours

Temporal attention is **not** GAT attention. GAT compares connected stations at a particular hour. Temporal attention compares the 24 historical representations for one station while making one forecast step.

At forecast step $k$, the current decoder state makes a query and compares it to each encoded history time:

$$
q_k=W_qs_{k-1},\qquad u_t=W_ee_t
$$

$$
score_{k,t}=v^T\tanh(u_t+q_k),\qquad
\beta_{k,t}=\frac{\exp(score_{k,t})}{\sum_{r=1}^{24}\exp(score_{k,r})}
$$

The temporal weights create a context vector:

$$
c_k=\sum_{t=1}^{24}\beta_{k,t}e_t
$$

In code, the encoded hour is 64 values, and its attention projection and query are 32 values. The softmax is over the 24 history hours, and the weighted sum uses the original 64-value encodings. A new context is calculated for each station and forecast hour. Without temporal attention, the ablation uses the simple average $c=\frac{1}{24}\sum_t e_t$ instead.

**Output of Step 5:** one 64-value history context $c_k$ per station and forecast hour.

![Actual temporal-attention weights, GRU recurrence, fusion dimensions, and forecast output](TEMPORAL_GRU_FUSION.png)

See [TEMPORAL_GRU_FUSION_GUIDE.md](TEMPORAL_GRU_FUSION_GUIDE.md) for a detailed explanation of the attention map, GRU gates/feedback, and fusion equations.

## 6. GRU: Generate The 24 Forecast Steps

The GRU decoder runs once for each forecast hour. At the first step, its previous-PM2.5 input is the last observed standardized PM2.5 from the history. At later steps it uses a learned internal feedback value from the preceding GRU state.

Before the GRU update, the previous scalar and 64-value context are joined and projected:

$$
u_k=\tanh\!\left(W_p[\tilde y_{k-1};c_k]+b_p\right)
$$

The joined input has 65 values and is projected to the GRU's 64-value input. PyTorch's GRU uses reset, update, candidate, and hidden-state calculations:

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

Here the reset gate $r_k$ controls how much older state is used to form a candidate; update gate $z_k$ controls the blend between the candidate and previous state. A separate linear layer turns $s_k$ into the feedback scalar $\tilde y_k$ for the next decoder step. **That feedback scalar is not the final reported forecast**; Step 7 produces the forecast value.

The decoder repeats for 24 steps. It returns a 64-value GRU state and a 64-value temporal context for every station and future hour, each with batch shape `(B,24,5,64)`. Teacher-forcing support exists in the module, but the normal training loop uses ratio zero and does not pass the target into the decoder.

## 7. Fuse Future Weather And Make PM2.5 Output

At each future hour and station, future temperature and humidity are projected from two input values to an eight-value weather embedding:

$$
w_k=W_m m_k+b_m\in\mathbb{R}^{8}
$$

The model concatenates the GRU state, temporal context, and weather embedding:

$$
f_k=[s_k;c_k;w_k]\in\mathbb{R}^{64+64+8}=\mathbb{R}^{136}
$$

A small prediction head computes:

$$
\hat z_k=W_2\,\operatorname{Dropout}\!\left(\operatorname{GELU}(W_1f_k+b_1)\right)+b_2
$$

Its layer widths are `136 → 64 → 1`. The output scalar $\hat z_k$ is **standardized PM2.5**, one estimate for one station at one forecast hour. Stacking all stations and hours gives:

$$
\hat Z\in\mathbb{R}^{B\times24\times5}
$$

Inference converts standardized predictions back to physical PM2.5 units:

$$
\widehat{PM}_{2.5}=\hat z\,\sigma_{PM_{2.5},train}+\mu_{PM_{2.5},train}
$$

One input window therefore produces 24 × 5 = **120 PM2.5 estimates** in $\mu\mathrm{g}/\mathrm{m}^3$. These are concentrations, not AQI scores or probabilities. Future weather is supplied to the model; there is no separate weather-prediction LSTM.

## After The Seven Steps: How Training Learns

During training, the model's standardized predictions are compared with the observed standardized targets. The default is masked Huber loss with $\delta=1$:

$$
\ell_\delta(e)=
\begin{cases}
\frac{1}{2}e^2,&|e|\leq\delta\\
\delta(|e|-\frac{1}{2}\delta),&|e|>\delta
\end{cases}
$$

$$
L=\frac{\sum_k q_k\,\ell_\delta(\hat z_k-z_k)}{\max(1,\sum_k q_k)}
$$

The mask $q_k$ excludes missing PM2.5 targets from the loss. Backpropagation computes how model parameters contributed to this error; AdamW uses those gradients to update the GAT, LSTM, attention, GRU, and fusion parameters. Checkpoint selection uses validation loss.
