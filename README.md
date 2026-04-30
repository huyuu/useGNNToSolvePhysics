# Physics-Informed GNN for Steady-State Thermal Conduction

A graph neural network that solves the 2D steady-state heat equation (Laplace's equation) using physics-informed learning. No ground truth data is needed — the model is trained entirely from the PDE residual.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
cd src
python train.py
```

This runs 20,000 iterations. Each iteration generates a fresh random rectangular grid (10–25 nodes per side) with random Dirichlet boundary conditions (0–100). The model learns to satisfy the discrete Laplacian = 0 constraint at interior nodes while matching prescribed boundary temperatures.

Training logs loss every 100 iterations and runs validation every 1,000 iterations. The best checkpoint is saved to `src/thermal_gnn.pth`.

## Project Structure

```
src/
├── Thermal.py           # GNN model (ThermalSurrogateGNN)
├── graph_generation.py  # Random 2D grid generation as PyG Data objects
├── physics_loss.py      # PDE residual loss and boundary condition loss
├── train.py             # Training loop with curriculum learning
└── validation.py        # Analytical Fourier series solution and error metrics
```

## How It Works

- **Model**: Message-passing GNN with 6 layers, residual connections, and LayerNorm. Takes node features `(x, y, boundary_flag, boundary_temp)` and edge features `(dx, dy, distance, thermal_conductivity)`, outputs a scalar temperature per node.
- **Loss**: Hybrid physics-informed loss combining discrete Laplacian residual (PDE loss) at interior nodes with boundary condition MSE. Boundary conditions are hard-enforced before computing the PDE residual.
- **Curriculum**: Over the first 2,000 iterations, PDE weight ramps from 0.1 to 1.0 and BC weight ramps from 50 to 10, prioritizing boundary satisfaction early in training.
- **Validation**: Compared against the analytical Fourier series solution for the "one hot wall" benchmark (top wall at 100, other walls at 0).
