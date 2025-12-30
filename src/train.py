from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

from build_dataset import load_dataset

# Build a model:

class MLP(nn.Module):
    # Tracks and stores internal weights
    # in_dim = number of inputs
    # hidden_dim = size of internal calculators
    # num_classes = number of possible answers
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), # weighted um of 12 numbers -> 32 new numbers
            nn.ReLU(), # If negative, collapse to zero
            nn.Linear(hidden_dim, num_classes), # Take 32  inner numbers -> final scores (logits)
        )

    def forward(self, x): # Pass x through Linear layers
        return self.net(x)


# Measures performance
# logits = outputs of model, y = correct answers
def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1) # Which index has largest value? (scores -> predicted labels)
    return (preds == y).float().mean().item() # Gets a numerical number


def main():
    # 1) Load dataset from your existing pipeline
    X, y, composers = load_dataset("data")

    # 2) Train/val split (so we can measure generalization)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    # test_size: 0.3 train data, 0.7 validation data
    # random_state: reproducible split
    # stratify: similar ratio to dataset in train, validation

    # 3) Convert to torch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)  # Basically arrays
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    # 4) DataLoaders (mini-batches)
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=8, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=64, shuffle=False)

    # TensorDataSet matches X data to y data
    # DataLoader Groups into batches of size 8
    # Shuffle during training: different order each time

    # 5) Model, loss, optimizer
    model = MLP(in_dim=12, hidden_dim=32, num_classes=len(composers))
    loss_fn = nn.CrossEntropyLoss() # How wrong am I function?
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2) # How to fix if wrong?
    # model.parameters(): weights and biases in Linear layers
    # learning rate: too big = jumps wildly, too small = very, very slow

    # 6) Training loop
    for epoch in range(1, 51): # epoch = one single pass over dataset
        model.train()
        train_losses = []
        train_accs = []

        for xb, yb in train_loader: # Batch by batch
            logits = model(xb) # MODEL MAKES PREDICTIONS
            loss = loss_fn(logits, yb)  # Measure of how bad guesses were

            optimizer.zero_grad()  # Forget old gradient information
            loss.backward() # How much did each internal weight contribute to loss?
            optimizer.step() # Use new gradients to adjust weights
            # Gradients: How does each weight influence loss function?

            train_losses.append(loss.item())
            train_accs.append(accuracy(logits, yb))

        # Validation
        model.eval()
        with torch.no_grad(): # Validation does NOT need gradient info
            val_accs = []
            for xb, yb in val_loader:
                logits = model(xb) # Run model on the validation data
                val_accs.append(accuracy(logits, yb))
            val_acc = float(np.mean(val_accs)) if len(val_accs) > 0 else 0.0 # Overall accuracy over all batches

        if epoch % 5 == 0 or epoch == 1: # What?
            print(
                f"Epoch {epoch:02d} | "
                f"train loss {np.mean(train_losses):.4f} | "
                f"train acc {np.mean(train_accs):.3f} | "
                f"val acc {val_acc:.3f}"
            )

    # 7) Save model (so you can show a real artifact)
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "composers": composers}, out_dir / "mlp_pitchclass.pt")
    # state dict: weights, parameters
    print("Saved model to artifacts/mlp_pitchclass.pt")
    print("Composer mapping:", composers)


if __name__ == "__main__":
    main()
