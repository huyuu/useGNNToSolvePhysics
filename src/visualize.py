"""Visualization of training history and temperature distributions.

Usage:
    python visualize.py                      # all plots (requires trained model + history)
    python visualize.py --training-only      # only training curves
    python visualize.py --temperature-only   # only temperature maps (requires trained model)
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from Thermal import ThermalSurrogateGNN, device
from graph_generation import generate_rectangular_grid
from validation import analytical_one_hot_wall


# ---------------------------------------------------------------------------
# Training history plots
# ---------------------------------------------------------------------------

def plot_training_history(history_path="training_history.json", save_dir="figures"):
    """Plot loss curves and validation metrics from a saved training history."""
    with open(history_path) as f:
        h = json.load(f)

    os.makedirs(save_dir, exist_ok=True)
    iters = h["iteration"]

    # --- Figure 1: Loss curves ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].semilogy(iters, h["total_loss"])
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Total Loss")
    axes[0].set_title("Total Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].semilogy(iters, h["pde_loss"], label="PDE")
    axes[1].semilogy(iters, h["bc_loss"], label="BC")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Loss")
    axes[1].set_title("PDE vs BC Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(iters, h["lr"])
    axes[2].set_xlabel("Iteration")
    axes[2].set_ylabel("Learning Rate")
    axes[2].set_title("Learning Rate Schedule")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Training Curves", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150, bbox_inches="tight")
    print(f"Saved {save_dir}/training_curves.png")

    # --- Figure 2: Validation metrics ---
    if h["val_iteration"]:
        fig2, axes2 = plt.subplots(1, 3, figsize=(16, 4))

        axes2[0].plot(h["val_iteration"], h["val_mae"], "o-")
        axes2[0].set_xlabel("Iteration")
        axes2[0].set_ylabel("MAE")
        axes2[0].set_title("Validation MAE")
        axes2[0].grid(True, alpha=0.3)

        axes2[1].plot(h["val_iteration"], h["val_max_err"], "s-", color="tab:orange")
        axes2[1].set_xlabel("Iteration")
        axes2[1].set_ylabel("Max Error")
        axes2[1].set_title("Validation Max Error")
        axes2[1].grid(True, alpha=0.3)

        axes2[2].plot(h["val_iteration"], h["val_rel_err"], "^-", color="tab:green")
        axes2[2].set_xlabel("Iteration")
        axes2[2].set_ylabel("Relative Error")
        axes2[2].set_title("Validation Relative Error")
        axes2[2].grid(True, alpha=0.3)

        fig2.suptitle("Validation Metrics (One-Hot-Wall 20x20)", fontsize=14, y=1.02)
        fig2.tight_layout()
        fig2.savefig(os.path.join(save_dir, "validation_metrics.png"), dpi=150, bbox_inches="tight")
        print(f"Saved {save_dir}/validation_metrics.png")

    plt.close("all")


# ---------------------------------------------------------------------------
# Temperature distribution helpers
# ---------------------------------------------------------------------------

def _predict_temperature(model, data):
    """Run model inference and return temperature as a 2D numpy grid."""
    data = data.to(device)
    with torch.no_grad():
        pred = model(data).squeeze(-1).cpu().numpy()
    nx, ny = data.nx, data.ny
    return pred.reshape(ny, nx)


def _reshape_to_grid(values, nx, ny):
    """Reshape a flat array of node values to a 2D (ny, nx) grid."""
    return values.reshape(ny, nx)


# ---------------------------------------------------------------------------
# Temperature map plots
# ---------------------------------------------------------------------------

def plot_one_hot_wall_comparison(model, nx=20, ny=20, T_top=100.0, save_dir="figures"):
    """Side-by-side: GNN prediction vs analytical solution vs error."""
    os.makedirs(save_dir, exist_ok=True)

    data = generate_rectangular_grid(nx, ny, bc_top=T_top,
                                      bc_bottom=0.0, bc_left=0.0, bc_right=0.0)
    pred_2d = _predict_temperature(model, data)

    x_np = data.x[:, 0].numpy()
    y_np = data.x[:, 1].numpy()
    analytical_flat = analytical_one_hot_wall(x_np, y_np, T_top=T_top)
    analytical_2d = _reshape_to_grid(analytical_flat, nx, ny)

    error_2d = np.abs(pred_2d - analytical_2d)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    extent = [0, 1, 0, 1]

    im0 = axes[0].imshow(pred_2d, origin="lower", extent=extent, cmap="hot",
                          vmin=0, vmax=T_top)
    axes[0].set_title("GNN Prediction")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(im0, ax=axes[0], label="T")

    im1 = axes[1].imshow(analytical_2d, origin="lower", extent=extent, cmap="hot",
                          vmin=0, vmax=T_top)
    axes[1].set_title("Analytical Solution")
    axes[1].set_xlabel("x")
    fig.colorbar(im1, ax=axes[1], label="T")

    im2 = axes[2].imshow(error_2d, origin="lower", extent=extent, cmap="viridis")
    axes[2].set_title("Absolute Error")
    axes[2].set_xlabel("x")
    fig.colorbar(im2, ax=axes[2], label="|Error|")

    fig.suptitle(f"One-Hot-Wall Benchmark ({nx}x{ny}, T_top={T_top})",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "one_hot_wall_comparison.png"),
                dpi=150, bbox_inches="tight")
    print(f"Saved {save_dir}/one_hot_wall_comparison.png")
    plt.close(fig)


def plot_temperature_gallery(model, nx=20, ny=20, save_dir="figures"):
    """Show predicted temperature fields for several boundary condition scenarios."""
    os.makedirs(save_dir, exist_ok=True)

    scenarios = [
        {"label": "Top=100, others=0",
         "bc": dict(bc_top=100, bc_bottom=0, bc_left=0, bc_right=0)},
        {"label": "Left=100, Right=0\nTop=50, Bottom=50",
         "bc": dict(bc_top=50, bc_bottom=50, bc_left=100, bc_right=0)},
        {"label": "All walls=25\n(uniform)",
         "bc": dict(bc_top=25, bc_bottom=25, bc_left=25, bc_right=25)},
        {"label": "Top=100, Bottom=100\nLeft=0, Right=0",
         "bc": dict(bc_top=100, bc_bottom=100, bc_left=0, bc_right=0)},
        {"label": "Top=0, Bottom=0\nLeft=100, Right=100",
         "bc": dict(bc_top=0, bc_bottom=0, bc_left=100, bc_right=100)},
        {"label": "Top=100, Bottom=0\nLeft=100, Right=0",
         "bc": dict(bc_top=100, bc_bottom=0, bc_left=100, bc_right=0)},
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    extent = [0, 1, 0, 1]

    for ax, scenario in zip(axes.flat, scenarios):
        data = generate_rectangular_grid(nx, ny, **scenario["bc"])
        pred_2d = _predict_temperature(model, data)

        im = ax.imshow(pred_2d, origin="lower", extent=extent, cmap="hot",
                        vmin=0, vmax=100)
        ax.set_title(scenario["label"], fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, label="T")

    fig.suptitle(f"Temperature Distributions for Various BCs ({nx}x{ny})",
                 fontsize=14, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "temperature_gallery.png"),
                dpi=150, bbox_inches="tight")
    print(f"Saved {save_dir}/temperature_gallery.png")
    plt.close(fig)


def plot_centerline_profiles(model, nx=20, ny=20, save_dir="figures"):
    """Plot temperature along the vertical centerline for the one-hot-wall case."""
    os.makedirs(save_dir, exist_ok=True)

    T_top = 100.0
    data = generate_rectangular_grid(nx, ny, bc_top=T_top,
                                      bc_bottom=0.0, bc_left=0.0, bc_right=0.0)
    pred_2d = _predict_temperature(model, data)

    x_np = data.x[:, 0].numpy()
    y_np = data.x[:, 1].numpy()
    analytical_2d = _reshape_to_grid(
        analytical_one_hot_wall(x_np, y_np, T_top=T_top), nx, ny
    )

    mid_x = nx // 2
    y_coords = np.linspace(0, 1, ny)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(y_coords, analytical_2d[:, mid_x], "k-", linewidth=2, label="Analytical")
    ax.plot(y_coords, pred_2d[:, mid_x], "ro--", markersize=4, label="GNN")
    ax.set_xlabel("y")
    ax.set_ylabel("Temperature")
    ax.set_title(f"Vertical Centerline (x=0.5) — One-Hot-Wall")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "centerline_profile.png"),
                dpi=150, bbox_inches="tight")
    print(f"Saved {save_dir}/centerline_profile.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_model(checkpoint_path="thermal_gnn.pth"):
    model = ThermalSurrogateGNN(node_features=4, edge_features=4, hidden_dim=64).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Visualize training and results")
    parser.add_argument("--training-only", action="store_true",
                        help="Only plot training curves (no model needed)")
    parser.add_argument("--temperature-only", action="store_true",
                        help="Only plot temperature maps (requires trained model)")
    parser.add_argument("--checkpoint", default="thermal_gnn.pth",
                        help="Path to model checkpoint")
    parser.add_argument("--history", default="training_history.json",
                        help="Path to training history JSON")
    parser.add_argument("--save-dir", default="../figures",
                        help="Directory to save figures")
    args = parser.parse_args()

    do_training = not args.temperature_only
    do_temperature = not args.training_only

    if do_training:
        if os.path.exists(args.history):
            plot_training_history(args.history, args.save_dir)
        else:
            print(f"Training history not found at {args.history}. "
                  f"Run train.py first, or use --temperature-only.")

    if do_temperature:
        if os.path.exists(args.checkpoint):
            model = load_model(args.checkpoint)
            plot_one_hot_wall_comparison(model, save_dir=args.save_dir)
            plot_temperature_gallery(model, save_dir=args.save_dir)
            plot_centerline_profiles(model, save_dir=args.save_dir)
        else:
            print(f"Checkpoint not found at {args.checkpoint}. "
                  f"Run train.py first, or use --training-only.")


if __name__ == "__main__":
    main()
