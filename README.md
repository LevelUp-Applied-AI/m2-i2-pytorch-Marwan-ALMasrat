[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/YUvA8hIt)
# Integration 2 — PyTorch: Housing Price Prediction

**Module 2 — Programming for AI & Data Science**

See the [Module 2 Integration Task Guide](https://levelup-applied-ai.github.io/aispire-14005-pages/modules/module-2/learner/integration-guide) for full instructions.

# Integration 2 — PyTorch Housing Price Prediction

**Module 2 · Programming for AI & Data Science**

---

## What the Model Predicts

The model predicts **residential property prices in Jordanian Dinars (JOD)** — a continuous numeric value representing the market price of a housing unit.

### Target Variable

| Variable | Description |
|---|---|
| `price_jod` | Sale price of the property in JOD. Observed range: 30,000 – 86,257 JOD in this run. |

### Input Features (5 total)

| Feature |Description |
|---|---|
| `area_sqm` |Total floor area in square meters. Strongest driver of price. |
| `bedrooms` | Number of bedrooms (1–5). More bedrooms generally increase price. |
| `floor` |  Floor number the unit is on (0–14). Higher floors carry a small premium. |
| `age_years` |  Age of the building in years. Older buildings reduce price. |
| `distance_to_center_km` | Distance from city center in km. Greater distance lowers price. |

All five features are **standardized** before training (zero mean, unit variance) so that large-scale features like `area_sqm` do not dominate gradient updates over small-scale ones like `bedrooms`.

---

## Training Configuration

| Setting | Value |
|---|---|
| **Optimizer** | Adam |
| **Learning rate** | 0.01 |
| **Loss function** | Mean Squared Error (MSELoss) |
| **Epochs** | 100 |
| **Dataset size** | 200 samples |
| **Tensor shapes** | X: `[200, 5]` · y: `[200, 1]` |

### Model Architecture

```
Input (5) → Linear(5 → 32) → ReLU → Linear(32 → 1) → Output (price)

```

## Training Outcome

The Last Epoch Loss  90: Loss = 1944665472.0000

The training showed a very slight decrease in the loss function.
---

The model did **not** converge meaningfully within 100 epochs.

---

## Behavioral Observation
During training, the loss gradually decreased but only slightly, and the resulting predictions were much lower than the actual prices. This indicates that the model learned the relationship between the features and the price, but it did not learn the correct price scale. This issue could potentially be addressed in several ways, such as improving the data quality, adjusting the model architecture, or tuning the training parameters.


## How to Run

```bash
# 1. Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install pandas numpy

# 2. Train and generate predictions
python train.py
```