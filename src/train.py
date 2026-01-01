from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from build_dataset import load_dataset

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """This function passes x through the linear layers."""
        return self.net(x)

def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    """This returns a float measuring the performance of each pass."""
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()

def main() -> None:
    data_dir = Path("data")
    X, y, composers = load_dataset(data_dir)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=8, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=64, shuffle=False)

    in_dim = X_train.shape[1]
    model = MLP(in_dim=in_dim, hidden_dim=32, num_classes=len(composers))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    for epoch in range(1, 51):
        model.train()
        train_losses = []
        train_accs = []

        for xb, yb in train_loader:
            logits = model(xb)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            train_accs.append(accuracy(logits, yb))

        # Validation
        model.eval()
        with torch.no_grad():
            val_accs = []
            for xb, yb in val_loader:
                logits = model(xb)
                val_accs.append(accuracy(logits, yb))
            val_acc = float(np.mean(val_accs)) if len(val_accs) > 0 else 0.0

        if epoch % 5 == 0 or epoch == 1: # log every 5 epochs + 1st
            print(
                f"Epoch {epoch:02d} | "
                f"train loss {np.mean(train_losses):.4f} | "
                f"train acc {np.mean(train_accs):.3f} | "
                f"val acc {val_acc:.3f}"
            )

    # Save model
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "composers": composers}, out_dir / "mlp_pitchclass.pt")
    print("Saved model to artifacts/mlp_pitchclass.pt")
    print("Composer mapping:", composers)


if __name__ == "__main__":
    main()
