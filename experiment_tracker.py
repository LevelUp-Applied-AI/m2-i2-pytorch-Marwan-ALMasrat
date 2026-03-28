import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import itertools
import json
import time


# ─── Model ─────────────────────────────────────────────────────────

class HousingModel(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(5, hidden_size)
        self.relu   = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


# ─── Train + Evaluate ──────────────────────────────────────────────

def run_experiment(X, y, config):
    torch.manual_seed(42)

    # Shuffle
    indices = torch.randperm(len(X))
    X = X[indices]
    y = y[indices]

    # Split 80/20
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Model
    model = HousingModel(config["hidden_size"])
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])

    start_time = time.time()

    # Training
    for epoch in range(config["epochs"]):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

    train_loss = loss.item()

    # Evaluation
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test)
        test_loss = criterion(test_preds, y_test).item()

    # Convert to numpy
    preds = test_preds.numpy().flatten()
    actual = y_test.numpy().flatten()

    # MAE
    mae = np.mean(np.abs(actual - preds))

    # R²
    ss_res = np.sum((actual - preds) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    elapsed = time.time() - start_time

    return {
        "learning_rate": config["learning_rate"],
        "hidden_size": config["hidden_size"],
        "epochs": config["epochs"],
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_mae": float(mae),
        "r2": float(r2),
        "time_sec": round(elapsed, 2)
    }


# ─── Main ─────────────────────────────────────────────────────────

def main():
    # ── Load Data ─────────────────────────────────────────
    df = pd.read_csv(r'C:\Users\User\PyTorch\m2-i2-pytorch-Marwan-ALMasrat\data\housing.csv')

    feature_cols = ['area_sqm', 'bedrooms', 'floor', 'age_years', 'distance_to_center_km']
    X = df[feature_cols]
    y = df[['price_jod']]

    # ── Standardization ───────────────────────────────────
    X_mean = X.mean()
    X_std  = X.std()
    X_scaled = (X - X_mean) / X_std

    # ── To Tensor ─────────────────────────────────────────
    X_tensor = torch.tensor(X_scaled.values, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32)

    # ── Hyperparameter Grid ───────────────────────────────
    learning_rates = [0.0001, 0.001, 0.01]
    hidden_sizes = [16, 32, 64, 128]
    epochs_list = [50, 100, 200]

    configs = list(itertools.product(learning_rates, hidden_sizes, epochs_list))

    results = []

    print(f"Running {len(configs)} experiments...\n")

    # ── Run Experiments ───────────────────────────────────
    for i, (lr, hs, ep) in enumerate(configs):
        config = {
            "learning_rate": lr,
            "hidden_size": hs,
            "epochs": ep
        }

        print(f"[{i+1}/{len(configs)}] LR={lr}, Hidden={hs}, Epochs={ep}")

        result = run_experiment(X_tensor, y_tensor, config)
        results.append(result)

    # ── Save Results ──────────────────────────────────────
    with open("experiments.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved experiments.json")

    # ── Leaderboard ───────────────────────────────────────
    results_sorted = sorted(results, key=lambda x: x["test_mae"])

    print("\nTop 10 Results:")
    import matplotlib.pyplot as plt

# ── Visualization ───────────────────────────────────────
    results_df = pd.DataFrame(results)

    plt.figure()

    
    for hs in results_df["hidden_size"].unique():
        subset = results_df[results_df["hidden_size"] == hs]
        plt.scatter(subset["learning_rate"], subset["test_mae"], label=f"HS={hs}")

    plt.xlabel("Learning Rate")
    plt.ylabel("Test MAE")
    plt.title("Experiment Summary: MAE vs Learning Rate")
    plt.legend()

    
    plt.savefig("experiment_summary.png")

    print("Saved experiment_summary.png")
    print("Rank | LR | Hidden | Epochs | MAE | R2 | Time")

    for i, r in enumerate(results_sorted[:10]):
        print(f"{i+1:>4} | {r['learning_rate']} | {r['hidden_size']} | {r['epochs']} | "
              f"{r['test_mae']:.2f} | {r['r2']:.2f} | {r['time_sec']}s")


if __name__ == "__main__":
    main()