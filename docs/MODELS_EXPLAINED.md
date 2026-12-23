# The models, explained simply

> Unfamiliar word? See the [word list](GLOSSARY.md). Short version of the whole project: [one page](PROJECT_IN_SIMPLE_WORDS.md).

Every model gets the same input: **one 2-second window = 200 time steps × 24 channels**
(4 sensors × 6 signals: gravity-free acceleration X/Y/Z and rotation speed X/Y/Z).
Every model gives the same output: **a score for each of the 8 classes**.
All of them use only attention (no CNNs) and the same small size (64 features, 4 heads, 2 layers).

A **token** is one "item" the Transformer looks at. The big difference between the models is
*what a token is*.

---

## 1. Vanilla Transformer — token = one moment in time
- 200 tokens, each holding all 24 sensor values at that moment.
- Attention finds which moments of the step matter.
- Weakness: all sensors are mixed together immediately, so it never learns "left foot vs right foot".
- Role: reference. Its score should be close to the base paper (macro-F1 ≈ 0.31). If it is, our
  data pipeline is correct.
- File: `src/models/vanilla_transformer.py`

## 2. iTransformer — token = one sensor channel
- 24 tokens, each holding the whole 2 s signal of one channel.
- Attention finds which channels move together (e.g. left foot vs right foot).
- Weakness: the timing inside a step is squeezed into one vector.
- Role: comparison, and it is also the *channel branch* of our model.
- File: `src/models/itransformer.py`

## 3. Crossformer — token = a short piece of one channel
- Each channel is cut into 10 pieces of 0.2 s → 24 × 10 tokens.
- Two-stage attention: first over time (inside each channel), then across channels
  (through a few "router" tokens, to keep it cheap).
- Weakness: treats all 24 channels as equal; does not know they sit on a body.
- Role: strongest existing rival.
- We kept only the encoder part, because the original was made for forecasting.
- File: `src/models/crossformer.py`

## 4. Proposed — body graph + channel view, fused
```
                 ┌── Graph branch ─────────────────────────────┐
 2 s window ───► │ 4 nodes: head, lower back, left foot, right │
                 │ foot. Edges: head–back, back–each foot,     │──┐
                 │ left foot–right foot. GAT every 0.1 s, then │  │
                 │ a Transformer over time.                    │  │   cross-attention
                 └─────────────────────────────────────────────┘  ├─► (each branch reads ─► gate ─► 8 classes
                 ┌── Channel branch (iTransformer) ────────────┐  │    the other)
 2 s window ───► │ 24 channel tokens                           │──┘
                 └─────────────────────────────────────────────┘
```
- **GAT (Graph Attention Network)**: each body part looks at the parts it is connected to and
  learns *how much* to listen to each. E.g. after a stroke, one foot behaves differently from the
  other; the left–right foot edge can capture that.
- **Temporal Transformer**: follows how this coordination changes during the step.
- **Cross-attention**: the graph view and the channel view can look at each other's findings.
- **Gate**: a number between 0 and 1 for each recording: how much to trust the graph branch vs
  the channel branch. We can read it out to explain decisions.
- File: `src/models/proposed.py`

## Ablations (to prove each part helps)
| Name | What is removed |
|------|-----------------|
| `ablation_graph_only` | the channel branch and the fusion |
| `itransformer` | the graph branch and the fusion (same as model 2) |
| `ablation_simple_fusion` | cross-attention and gate (branches are just glued together) |

If the full proposed model beats all three, the fusion really adds value.
