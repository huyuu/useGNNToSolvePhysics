import torch
import numpy as np

from Thermal import device
from graph_generation import generate_rectangular_grid


def analytical_one_hot_wall(x, y, T_top=100.0, lx=1.0, ly=1.0, n_terms=50):
    """Analytical Fourier series solution for steady-state heat conduction.

    Boundary conditions: T_top = T_top, T_bottom = T_left = T_right = 0.
    Laplace equation: d2T/dx2 + d2T/dy2 = 0

    Solution: T(x,y) = sum_{n=1,3,5,...} (4*T_top/(n*pi)) *
              sin(n*pi*x/lx) * sinh(n*pi*y/lx) / sinh(n*pi*ly/lx)
    """
    T = np.zeros_like(x)
    for k in range(n_terms):
        n = 2 * k + 1  # odd terms only
        coeff = 4.0 * T_top / (n * np.pi)
        sin_term = np.sin(n * np.pi * x / lx)
        # Numerically stable sinh ratio to avoid inf/inf for large n.
        # sinh(a)/sinh(b) = exp(a-b) * (1-exp(-2a)) / (1-exp(-2b))
        # Since y <= ly, we have a <= b so exp(a-b) <= 1 — no overflow.
        a = n * np.pi * y / lx
        b = n * np.pi * ly / lx
        sinh_ratio = np.exp(a - b) * (1.0 - np.exp(-2.0 * a)) / (1.0 - np.exp(-2.0 * b))
        T += coeff * sin_term * sinh_ratio
    return T


def validate_one_hot_wall(model, nx=20, ny=20, T_top=100.0):
    """Validate model against analytical one-hot-wall solution.

    Returns (MAE, max_error, relative_error) on interior nodes.
    """
    data = generate_rectangular_grid(nx, ny, bc_top=T_top,
                                      bc_bottom=0.0, bc_left=0.0, bc_right=0.0)
    data = data.to(device)

    pred_temp = model(data).squeeze(-1)

    # Analytical solution at all node positions
    x_np = data.x[:, 0].cpu().numpy()
    y_np = data.x[:, 1].cpu().numpy()
    T_analytical = analytical_one_hot_wall(x_np, y_np, T_top=T_top)
    T_analytical = torch.tensor(T_analytical, dtype=torch.float32, device=device)

    # Evaluate only at interior nodes
    interior = data.interior_mask
    pred_interior = pred_temp[interior]
    analytical_interior = T_analytical[interior]

    errors = torch.abs(pred_interior - analytical_interior)
    mae = errors.mean().item()
    max_err = errors.max().item()
    rel_err = (errors.sum() / (analytical_interior.abs().sum() + 1e-8)).item()

    return mae, max_err, rel_err


def validate_symmetric(model, nx=20, ny=20):
    """Qualitative check: symmetric BCs should give ~expected center temperature.

    BCs: left=100, right=0, top=50, bottom=50 => center should be ~50.
    """
    data = generate_rectangular_grid(nx, ny, bc_left=100.0, bc_right=0.0,
                                      bc_top=50.0, bc_bottom=50.0)
    data = data.to(device)

    pred_temp = model(data).squeeze(-1)

    # Center node
    cx = nx // 2
    cy = ny // 2
    center_idx = cy * nx + cx
    center_temp = pred_temp[center_idx].item()

    print(f"Symmetric BC validation ({nx}x{ny}):")
    print(f"  Center temperature: {center_temp:.2f} (expected ~50.0)")
    print(f"  Error: {abs(center_temp - 50.0):.2f}")
    return center_temp
