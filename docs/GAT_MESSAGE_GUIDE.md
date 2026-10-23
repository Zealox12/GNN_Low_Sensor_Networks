# What A GAT Message Means

![GAT diagram showing binary graph edges, messages into S1, actual attention weights, and aggregation](GAT_MESSAGE_FLOW.png)

## The Two Different Things

### Binary graph value

The graph is an adjacency matrix `A`. In this project, `A[source, target]` is either 0 or 1:

- **1:** this source is allowed to send information to this target at this hour.
- **0:** this source-to-target connection is absent, so the GAT does not use that message.

Binary means the graph answers **yes or no**. A `1` does not mean “100% influence,” and a `0.7` is not used as an edge strength. The saved graph is binary; learned attention supplies the relative weights.

### Message

A message is not a parcel of pollution travelling between sensors. It is a vector of learned numbers representing a station's input features and the information it has processed so far. These features include pollution and weather context.

The source node's vector is transformed by learned model weights and can be passed along an allowed directed edge. The target combines messages from its incoming neighbors with its own self-message. This lets S1 use information from S4 and S5 when the current graph has `S4 -> S1` and `S5 -> S1`.

## The GAT Operation, One Target At A Time

For each allowed source-to-target edge, a GAT head transforms node vectors and calculates an attention score:

$$
z_i=W x_i,\qquad
e_{ij}=\operatorname{LeakyReLU}(a_s^Tz_i+a_t^Tz_j)
$$

The scores for all sources pointing to the same target are normalized with softmax:

$$
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal{N}^{-}(j)}\exp(e_{kj})},\qquad
\sum_{i\in\mathcal{N}^{-}(j)}\alpha_{ij}=1
$$

Then the target forms a weighted combination:

$$
h'_j=\phi\left(\sum_{i\in\mathcal{N}^{-}(j)}\alpha_{ij}z_i\right)
$$

For target **S1** in the diagram, the allowed incoming sources are S4, S5, and S1 itself. S1's self-loop is added inside PyTorch Geometric. S2 has no edge to S1 in this hour, so it does not contribute to S1's GAT aggregation.

## What The Diagram's Weights Show

The bars are the **actual final-layer attention values** from the saved checkpoint for the first training window at **August 1, 2025, 00:00 UTC**, looking at target S1. The model has two attention heads, so each source has one value per head:

| Message source into S1 | Head 1 | Head 2 |
|---|---:|---:|
| S1 self-loop | 0.3330 | 0.3333 |
| S4 | 0.3332 | 0.3333 |
| S5 | 0.3338 | 0.3335 |

Each column sums to approximately 1; small rounding explains any displayed total slightly above or below 1. These values are nearly equal **for this one sample, target, and hour**. They are not fixed graph values and should not be generalized to every station or time. The graph controls which sources may send; the model's learned attention weights can vary with the input.

## Where This Happens In The Model

The spatial GAT is applied separately at each of the 24 history hours. In the current configuration:

1. The first layer maps each station's 7 input features to two 16-value heads and concatenates them, producing 32 values.
2. ELU and dropout are applied between the graph layers.
3. The second layer maps those 32 values to two 16-value heads and averages the heads, producing 16 spatial features per station.

For a batch, the GAT transforms `(B, 24, 5, 7)` into `(B, 24, 5, 16)`. The Bi-LSTM and forecast decoder process these spatial features afterward. GAT's message is an intermediate representation, not a final PM2.5 prediction.

## Source Files

- `src/models/spatial_gat.py` defines the two `GATConv` layers and can return attention weights.
- `src/engine/graph_builder.py` converts each nonzero adjacency entry into a directed PyG edge.
- `scripts/plot_gat_message_flow.py` regenerates the diagram and extracts actual attention weights from the saved checkpoint.

Regenerate the image from the repository root:

```powershell
python scripts/plot_gat_message_flow.py
```