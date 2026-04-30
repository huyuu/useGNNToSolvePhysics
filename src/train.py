import json

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from Thermal import ThermalSurrogateGNN, device
from graph_generation import generate_random_training_graph
from physics_loss import physics_informed_loss
from validation import validate_one_hot_wall


def curriculum_weights(iteration, ramp_iterations=2000):
    """Ramp weight_pde from 0.1 -> 1.0 and weight_bc from 50 -> 10."""
    t = min(iteration / ramp_iterations, 1.0)
    weight_pde = 0.1 + 0.9 * t
    weight_bc = 50.0 - 40.0 * t
    return weight_pde, weight_bc


def train():
    num_iterations = int(2e5)
    lr = 1e-3
    lr_min = 1e-6
    max_grad_norm = 1.0
    log_every = 100
    validate_every = 1000
    checkpoint_path = "thermal_gnn.pth"

    model = ThermalSurrogateGNN(node_features=4, edge_features=4, hidden_dim=64).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_iterations, eta_min=lr_min)

    print(f"Training on {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_val_mae = float('inf')
    history = {"iteration": [], "total_loss": [], "pde_loss": [], "bc_loss": [], "lr": [],
               "val_iteration": [], "val_mae": [], "val_max_err": [], "val_rel_err": []}

    for iteration in range(1, num_iterations + 1):
        model.train()

        data = generate_random_training_graph()
        data = data.to(device)

        weight_pde, weight_bc = curriculum_weights(iteration)

        pred_temp = model(data)
        total_loss, loss_pde, loss_bc = physics_informed_loss(
            pred_temp, data, weight_pde=weight_pde, weight_bc=weight_bc
        )

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        scheduler.step()

        if iteration % log_every == 0:
            lr_current = scheduler.get_last_lr()[0]
            history["iteration"].append(iteration)
            history["total_loss"].append(total_loss.item())
            history["pde_loss"].append(loss_pde)
            history["bc_loss"].append(loss_bc)
            history["lr"].append(lr_current)
            print(f"[{iteration:>6d}/{num_iterations}] "
                  f"loss={total_loss.item():.6f}  "
                  f"pde={loss_pde:.6f}  bc={loss_bc:.6f}  "
                  f"w_pde={weight_pde:.2f}  w_bc={weight_bc:.1f}  "
                  f"lr={lr_current:.2e}")

        if iteration % validate_every == 0:
            model.eval()
            with torch.no_grad():
                mae, max_err, rel_err = validate_one_hot_wall(model, nx=20, ny=20)
            history["val_iteration"].append(iteration)
            history["val_mae"].append(mae)
            history["val_max_err"].append(max_err)
            history["val_rel_err"].append(rel_err)
            print(f"  >>> Validation (one-hot-wall 20x20): "
                  f"MAE={mae:.4f}  MaxErr={max_err:.4f}  RelErr={rel_err:.4f}")

            if mae < best_val_mae:
                best_val_mae = mae
                torch.save(model.state_dict(), checkpoint_path)
                print(f"  >>> Saved checkpoint (MAE={mae:.4f})")

            model.train()

    # Final save
    torch.save(model.state_dict(), checkpoint_path)
    with open("training_history.json", "w") as f:
        json.dump(history, f)
    print(f"\nTraining complete. Final checkpoint saved to {checkpoint_path}")
    print(f"Training history saved to training_history.json")
    print(f"Best validation MAE: {best_val_mae:.4f}")


if __name__ == "__main__":
    train()
