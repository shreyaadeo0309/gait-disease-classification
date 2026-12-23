# Word list: what the technical words mean

Every technical word used in our documents, explained in plain language. Listed in the order you
meet them in the project.

## About the data

| Word | What it means |
|---|---|
| **Gait** | The way a person walks. |
| **IMU / motion sensor** | A small sensor worn on the body. It measures how fast it speeds up and how fast it turns. We have 4: head, lower back, left foot, right foot. |
| **Recording** | One walking test of one person (walk about 10 m, turn, walk back). 1,351 recordings in total. |
| **Channel** | One stream of numbers from a sensor, e.g. "left foot, turning speed, X direction". We use 24 channels. |
| **Gravity-free acceleration** | The sensor's movement with the pull of the Earth removed. We use it because gravity looks different on the two sensor brands. |
| **Sampling rate (100 Hz)** | The sensor writes 100 numbers per second. |
| **Window** | A 2-second slice of a recording (200 numbers per channel). Models read one window at a time. |
| **50 % overlap** | Each window starts 1 second after the previous one, so neighbouring windows share half their data. |
| **Class** | One of the 8 groups we sort people into: healthy, stroke, Parkinson's, CIPN, RIL, knee arthritis, hip arthritis, ACL injury. |
| **Sensor brand** | The company that made the sensors: XSens or TechnoConcept. Different hospitals used different brands. |

## About testing fairly

| Word | What it means |
|---|---|
| **Subject-wise split** | We split **people**, not windows. A person is either in training or in testing, never both, so the model is always tested on strangers. |
| **Fold** | One of 5 groups of people. Each fold takes one turn as the test group while the other 4 are used for training. |
| **5-fold cross-validation** | Doing the train-then-test cycle 5 times, so every person is tested exactly once. We report the average of the 5 results. |
| **Training people** | The people the model learns from. |
| **Validation people** | A few training people kept aside to check progress during training (like a practice exam). |
| **Test people** | People the model has never seen. Their results are the real score (like the final exam). |
| **Data leakage** | Accidentally letting the model see test data during training. It makes scores look better than they really are. We prevent it. |
| **Normalisation / z-score** | Rescaling every channel so it has an average of 0 and a typical size of 1, so all sensors are on the same scale. We compute it from training people only. |
| **Augmentation** | Making small random changes to training windows (slightly bigger or smaller, a bit of noise), so the model learns the pattern, not the exact numbers. |

## About training

| Word | What it means |
|---|---|
| **Model** | The program that learns to look at a window and guess the class. |
| **Parameters** | The numbers inside a model that change during learning. More parameters = bigger model. Ours have 113k–281k; the base paper's has 610k. |
| **Epoch** | One full pass over all the training windows. |
| **Loss** | A number that says how wrong the model's guesses are. Training tries to make it small. |
| **Class-weighted loss** | Mistakes on small classes (e.g. ACL, only 11 people) count more, so the model doesn't ignore them. |
| **AdamW (optimiser)** | The standard method that adjusts the parameters to reduce the loss. |
| **Early stopping** | Stop training when the validation score stops improving for 8 epochs, and keep the best version. |
| **Overfitting** | The model memorises the training people instead of learning the general pattern, so it does worse on new people. |
| **GPU / Colab** | A graphics card that trains models much faster. Google Colab lends one for free. |

## About the models

| Word | What it means |
|---|---|
| **Transformer** | A type of model that decides which parts of its input to pay most attention to. |
| **Attention** | The model gives each part of the input a weight: "how important is this part for that part?" |
| **Token** | One item the Transformer looks at. The models differ in what a token is (a moment in time, a channel, a short piece of a channel, a body part). |
| **Vanilla Transformer** | The basic Transformer. One token = all 24 values at one moment. Our reference model. |
| **iTransformer** | "Inverted" Transformer. One token = one channel's whole 2-second signal. |
| **Crossformer** | Looks across time first, then across channels. One token = 0.2 s of one channel. |
| **Graph** | A set of points (nodes) joined by lines (edges). Ours: 4 body parts joined like the body (head–back, back–each foot, foot–foot). |
| **GAT (Graph Attention Network)** | Attention on a graph: each body part decides how much to "listen" to each body part it is connected to. |
| **Branch** | One path inside our model. We have a **graph branch** (body graph + time) and a **channel branch** (iTransformer). |
| **Fusion** | Combining the two branches into one answer. |
| **Cross-attention** | Each branch looks at what the other branch found. |
| **Gate** | A number from 0 to 1 that mixes the branches: 1 = trust the graph branch, 0 = trust the channel branch. |
| **Proposed model** | Our own model: graph branch + channel branch, joined by cross-attention and the gate. |
| **CNN** | Another type of model (convolutional network). We don't use any; all our models use attention only. |

## About the results

| Word | What it means |
|---|---|
| **Accuracy** | Out of all recordings, the share the model got right. 0.55 = 55 %. Guessing would give about 12.5 %. |
| **Precision** | When the model says "stroke", how often it is really stroke. |
| **Recall** | Out of all real stroke patients, how many the model found. |
| **F1** | One score that combines precision and recall (high only if both are high). |
| **Macro-F1** | The F1 of each of the 8 classes, averaged equally. Small classes count as much as big ones, so it is our **main score**. |
| **± (standard deviation)** | How much the score changed between the 5 folds. If two models differ by less than this, they are "about the same". |
| **Confusion matrix** | A table of true class (rows) vs predicted class (columns). It shows which diseases get mixed up. |
| **Base paper** | The published study we compare with (Wu et al. 2026). Its 8-class macro-F1 is 0.309. |
| **Ablation** | Testing our model with one part removed, to see if that part really helps. |
| **Shortcut** | When a model uses an unrelated hint (like sensor brand or age) instead of the real disease. |
| **Shortcut check** | Comparing accuracy inside one class across brands or ages. A big difference suggests a shortcut. |
| **Explainability** | Showing *why* the model decided something, e.g. which body parts it relied on. |
| **Limitation** | Something that weakens or limits our results, written down honestly. |
| **Future work** | Ideas to improve the project later. |
