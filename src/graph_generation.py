import torch
import numpy as np
from torch_geometric.data import Data


def generate_rectangular_grid(nx, ny, lx=1.0, ly=1.0,
                              bc_left=0.0, bc_right=0.0,
                              bc_bottom=0.0, bc_top=0.0,
                              thermal_conductivity=1.0):
    """Build a PyG Data object for a 2D rectangular grid.

    Node features: (x, y, boundary_flag, boundary_temp) -- 4 features
    Edge features: (dx, dy, distance, thermal_conductivity) -- 4 features
    4-connected bidirectional edges.
    """
    hx = lx / (nx - 1)
    hy = ly / (ny - 1)

    # Node positions
    xs = torch.linspace(0, lx, nx)
    ys = torch.linspace(0, ly, ny)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # shape (ny, nx)
    grid_x = grid_x.reshape(-1)
    grid_y = grid_y.reshape(-1)

    num_nodes = nx * ny

    # Boundary masks
    # Node index for (ix, iy) = iy * nx + ix
    boundary_flag = torch.zeros(num_nodes)
    boundary_temp = torch.zeros(num_nodes)

    for idx in range(num_nodes):
        ix = idx % nx
        iy = idx // nx
        is_boundary = False
        temp = 0.0
        # Corners get averaged (or we can pick one -- here we average adjacent walls)
        temps = []
        if ix == 0:
            is_boundary = True
            temps.append(bc_left)
        if ix == nx - 1:
            is_boundary = True
            temps.append(bc_right)
        if iy == 0:
            is_boundary = True
            temps.append(bc_bottom)
        if iy == ny - 1:
            is_boundary = True
            temps.append(bc_top)
        if is_boundary:
            boundary_flag[idx] = 1.0
            boundary_temp[idx] = sum(temps) / len(temps)

    boundary_mask = boundary_flag.bool()
    interior_mask = ~boundary_mask

    # Node features: (x, y, boundary_flag, boundary_temp)
    node_features = torch.stack([grid_x, grid_y, boundary_flag, boundary_temp], dim=1)

    # Edges: 4-connected grid, bidirectional
    src_list = []
    dst_list = []
    for iy in range(ny):
        for ix in range(nx):
            idx = iy * nx + ix
            # right neighbor
            if ix + 1 < nx:
                src_list.append(idx)
                dst_list.append(idx + 1)
                src_list.append(idx + 1)
                dst_list.append(idx)
            # top neighbor
            if iy + 1 < ny:
                src_list.append(idx)
                dst_list.append(idx + nx)
                src_list.append(idx + nx)
                dst_list.append(idx)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)

    # Edge features: (dx, dy, distance, thermal_conductivity)
    src_pos = torch.stack([grid_x[edge_index[0]], grid_y[edge_index[0]]], dim=1)
    dst_pos = torch.stack([grid_x[edge_index[1]], grid_y[edge_index[1]]], dim=1)
    diff = dst_pos - src_pos
    dx = diff[:, 0]
    dy = diff[:, 1]
    dist = torch.sqrt(dx**2 + dy**2)
    k = torch.full_like(dist, thermal_conductivity)
    edge_attr = torch.stack([dx, dy, dist, k], dim=1)

    data = Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_attr,
        boundary_mask=boundary_mask,
        interior_mask=interior_mask,
        hx=hx,
        hy=hy,
        nx=nx,
        ny=ny,
    )
    return data


def generate_random_training_graph(nx_range=(10, 25), ny_range=(10, 25),
                                   temp_range=(0.0, 100.0)):
    """Generate a random grid with random boundary temperatures."""
    nx = np.random.randint(nx_range[0], nx_range[1] + 1)
    ny = np.random.randint(ny_range[0], ny_range[1] + 1)
    bc_left = np.random.uniform(*temp_range)
    bc_right = np.random.uniform(*temp_range)
    bc_bottom = np.random.uniform(*temp_range)
    bc_top = np.random.uniform(*temp_range)
    return generate_rectangular_grid(nx, ny,
                                     bc_left=bc_left, bc_right=bc_right,
                                     bc_bottom=bc_bottom, bc_top=bc_top)
