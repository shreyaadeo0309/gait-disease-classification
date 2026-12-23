# Our project in simple words (one page)

Unfamiliar word? See the [word list](GLOSSARY.md).

## 1. The problem
Many diseases change the way people walk. Small motion sensors worn on the body can record a walk.
Telling a healthy walk from an unhealthy one is easy, but telling **which** disease it is, is hard.
The best published result on our dataset, for 8 classes, has a main score (macro-F1) of only **0.309**.

## 2. The data
- 260 people, 1,351 walking recordings, 8 classes: healthy, stroke, Parkinson's, two kinds of nerve
  damage (CIPN and RIL), knee arthritis, hip arthritis, ACL injury.
- 4 sensors: head, lower back, left foot, right foot.
- We cleaned the data, kept only the walking part, used 24 signals, and cut every walk into 2-second
  pieces (32,975 pieces).

## 3. Testing fairly
We split **people** into 5 groups. Each model learns from 4 groups and is tested on the 5th, and this is
repeated 5 times. So every score comes from **people the model has never seen**.

## 4. The models we compared
1. **Vanilla Transformer:** reads the walk moment by moment (our reference).
2. **iTransformer:** reads each signal as a whole.
3. **Crossformer:** reads short pieces of each signal, over time and across signals.
4. **Our model:** treats the 4 sensors as a small **body map** (head – back – feet, left foot – right
   foot), adds the iTransformer view, and combines the two.

All four were trained and tested in exactly the same way.

## 5. What we found
| Model | Main score (macro-F1) |
|---|---|
| Crossformer | 0.457 |
| **Our model** | **0.449** |
| Vanilla Transformer | 0.429 |
| iTransformer | 0.326 |
| Base paper | 0.309 |

- **Three of our four models beat the published result** by a wide margin.
- **Our model is tied with the best one (Crossformer).** The small gap is within the normal up-and-down
  between test groups.
- **Our model is the most stable:** it gives similar results for every group of test people.
- **Our model is the best at knee arthritis and at the bone and joint diseases** in general.
  Crossformer is better at the brain and nerve diseases.
- **Removing parts of our model makes it worse or less stable.** The body map is the useful part, and
  the way we combine the two views matters.

## 6. Honest problems we found
- **Sensor brand:** different hospitals used different sensor brands, and the models partly learned
  the brand instead of the disease. This affects every model, ours too. The base paper never checked this.
- **Age:** older healthy people and young ACL patients are harder to classify correctly.
- **Explanation:** we hoped our model would show which body parts matter for each disease. In practice
  it spreads its attention evenly, so this explanation is weak.
- **Memorising:** all models memorise the training people quickly. Small groups (only 11 ACL patients)
  make some scores uncertain.

## 7. In one sentence
We built a fair test of four attention-based models for recognising 8 walking-related diseases from
body sensors. Our body-map model matches the best existing model, is the most stable, and is the best at
knee arthritis. All of them beat the published result, and we openly report the brand shortcut that
affects them all.

---
More detail: [results](RESULTS.md) · [how the models work](MODELS_EXPLAINED.md) ·
[diary of everything we did](PROJECT_LOG.md) · [how to run](HOW_TO_RUN.md)
