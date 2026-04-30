# Physics-Informed GNN for Steady-State Thermal Conduction

A graph neural network that solves the 2D steady-state heat equation (Laplace's equation) using physics-informed learning. No ground truth data is needed — the model is trained entirely from the PDE residual.

## Results

### Training Curves

![Training Curves](src/figures/training_curves.png)

Three panels showing the training dynamics over 20,000 iterations. **Left**: Total loss on a log scale, dropping from ~10^5 to ~1, demonstrating stable convergence. **Center**: PDE residual loss (blue) vs boundary condition loss (orange) plotted separately — the BC loss decreases faster early on due to the curriculum weighting strategy, while the PDE loss catches up as its weight ramps up. **Right**: Cosine-annealing learning rate schedule decaying from 1e-3 to near zero.

### Validation Metrics

![Validation Metrics](src/figures/validation_metrics.png)

Validation against the analytical Fourier series solution on a 20x20 "one-hot-wall" benchmark (top wall at 100, others at 0), evaluated every 1,000 iterations. **Left**: Mean Absolute Error (MAE) decreasing from ~18 to ~10-12 over training. **Center**: Maximum pointwise error dropping from ~70 to ~20-30. **Right**: Relative error decreasing from ~1.1 to ~0.4, showing the model progressively learns the correct temperature distribution.

### One-Hot-Wall Benchmark Comparison

![One-Hot-Wall Comparison](src/figures/one_hot_wall_comparison.png)

Side-by-side comparison on the standard benchmark where the top wall is held at 100 and all other walls at 0. **Left**: GNN-predicted temperature field. **Center**: Analytical (Fourier series) solution. **Right**: Absolute error map. The GNN captures the overall heat diffusion pattern well — temperatures are highest near the top wall and decay toward the bottom. The largest errors (~10-20) appear in the interior midfield where the temperature gradient is steepest.

### Temperature Gallery

![Temperature Gallery](src/figures/temperature_gallery.png)

GNN predictions for six different boundary condition configurations on a 20x20 grid, demonstrating the model's ability to generalize across unseen scenarios. Configurations include: single hot wall (top=100), opposing gradients (left=100, right=0), uniform temperature (all walls=25), symmetric heating (top=bottom=100), and multi-wall combinations. The model produces physically plausible temperature distributions in all cases — heat flows from hot to cold boundaries and uniform BCs yield a flat field.

### Centerline Profile

![Centerline Profile](src/figures/centerline_profile.png)

Temperature along the vertical centerline (x=0.5) for the one-hot-wall benchmark. The black solid line is the analytical Fourier series solution and the red dashed line is the GNN prediction. The GNN overestimates temperatures in the lower-to-mid region (y=0.1–0.6), predicting a more linear profile compared to the analytical solution's characteristic concave shape. Both curves agree at the boundaries (0 at y=0, 100 at y=1) and converge near the top wall.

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
├── validation.py        # Analytical Fourier series solution and error metrics
└── visualize.py         # Training curves and temperature distribution plots
```

## How It Works

- **Model**: Message-passing GNN with 6 layers, residual connections, and LayerNorm. Takes node features `(x, y, boundary_flag, boundary_temp)` and edge features `(dx, dy, distance, thermal_conductivity)`, outputs a scalar temperature per node.
- **Loss**: Hybrid physics-informed loss combining discrete Laplacian residual (PDE loss) at interior nodes with boundary condition MSE. Boundary conditions are hard-enforced before computing the PDE residual.
- **Curriculum**: Over the first 2,000 iterations, PDE weight ramps from 0.1 to 1.0 and BC weight ramps from 50 to 10, prioritizing boundary satisfaction early in training.
- **Validation**: Compared against the analytical Fourier series solution for the "one hot wall" benchmark (top wall at 100, other walls at 0).

## Visualization

After training, generate all plots:

```bash
cd src
python visualize.py
```

Figures are saved to `src/figures/`. Options:

```bash
python visualize.py --training-only       # only loss curves (no model needed)
python visualize.py --temperature-only    # only temperature maps
python visualize.py --checkpoint my.pth   # use a specific checkpoint
python visualize.py --save-dir output/    # save to a different directory
```

Generated plots:

| File | Contents |
|------|----------|
| `training_curves.png` | Total loss, PDE vs BC loss, learning rate schedule |
| `validation_metrics.png` | MAE, max error, and relative error over training |
| `one_hot_wall_comparison.png` | GNN prediction vs analytical solution vs error map |
| `temperature_gallery.png` | Temperature fields for 6 different boundary condition scenarios |
| `centerline_profile.png` | GNN vs analytical temperature along the vertical centerline |
