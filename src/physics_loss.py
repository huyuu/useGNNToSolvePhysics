import torch


def compute_pde_residual_scatter(pred_temp, data):
    """Compute the discrete Laplacian residual using scatter operations.

    For each edge (src -> dst), the contribution is (T_src - T_dst).
    scatter_add at each dst node sums all neighbor contributions -> Laplacian residual.
    Scale-invariant formulation (no /h^2) to avoid gradient explosion on fine grids.

    Returns residual at interior nodes only.
    """
    edge_index = data.edge_index
    src, dst = edge_index[0], edge_index[1]

    T_src = pred_temp[src].squeeze(-1)
    T_dst = pred_temp[dst].squeeze(-1)

    edge_contribution = T_src - T_dst  # (T_neighbor - T_center) for each edge

    num_nodes = pred_temp.size(0)
    laplacian_residual = torch.zeros(num_nodes, device=pred_temp.device)
    laplacian_residual.scatter_add_(0, dst, edge_contribution)

    # Only return interior node residuals
    interior_mask = data.interior_mask
    return laplacian_residual[interior_mask]


def physics_informed_loss(pred_temp, data, weight_pde=1.0, weight_bc=10.0):
    """Total physics-informed loss with hybrid BC enforcement.

    1. Hard-enforce BCs on a copy of predictions before computing PDE residual.
    2. L_pde: MSE of Laplacian residual at interior nodes.
    3. L_bc: MSE of predicted vs prescribed boundary temperature (soft loss so
       model learns to predict BCs directly).
    """
    boundary_mask = data.boundary_mask
    boundary_temp = data.x[:, 3]  # prescribed boundary temperature

    # Soft BC loss: model should learn to predict correct boundary values
    pred_squeeze = pred_temp.squeeze(-1)
    loss_bc = torch.mean((pred_squeeze[boundary_mask] - boundary_temp[boundary_mask]) ** 2)

    # Hard-enforce BCs for PDE residual computation
    pred_hard = pred_squeeze.clone()
    pred_hard[boundary_mask] = boundary_temp[boundary_mask]

    # PDE residual with hard-enforced BCs
    interior_residual = compute_pde_residual_scatter(pred_hard.unsqueeze(-1), data)
    loss_pde = torch.mean(interior_residual ** 2)

    total_loss = weight_pde * loss_pde + weight_bc * loss_bc
    return total_loss, loss_pde.item(), loss_bc.item()
