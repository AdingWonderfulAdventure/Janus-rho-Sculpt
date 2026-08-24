from __future__ import annotations



from collections import deque

from typing import Any



import dgl

import torch

import torch.nn.functional as F

from torch.nn.functional import one_hot





def build_real_mask(atom_type_idx: torch.Tensor, mask_type_idx: int, fake_type_idx: int | None) -> torch.Tensor:

    real_mask = atom_type_idx != int(mask_type_idx)

    if fake_type_idx is not None:

        real_mask = real_mask & (atom_type_idx != int(fake_type_idx))

    return real_mask





def build_stability_masks(

    atom_type_history: deque[torch.Tensor],

    current_atom_type_idx: torch.Tensor,

    *,

    mask_type_idx: int,

    fake_type_idx: int | None,

    stable_real_window: int,

    stable_type_window: int,

) -> tuple[torch.Tensor, torch.Tensor]:

    device = current_atom_type_idx.device

    n_atoms = int(current_atom_type_idx.shape[0])

    stable_real_mask = torch.ones((n_atoms,), dtype=torch.bool, device=device)

    stable_type_mask = torch.ones((n_atoms,), dtype=torch.bool, device=device)



    history_list = list(atom_type_history)

    if stable_real_window > 1:

        if len(history_list) < stable_real_window:

            stable_real_mask = torch.zeros((n_atoms,), dtype=torch.bool, device=device)

        else:

            for hist in history_list[-stable_real_window:]:

                stable_real_mask &= build_real_mask(hist.to(device), mask_type_idx, fake_type_idx)



    if stable_type_window > 1:

        if len(history_list) < stable_type_window:

            stable_type_mask = torch.zeros((n_atoms,), dtype=torch.bool, device=device)

        else:

            for hist in history_list[-stable_type_window:]:

                stable_type_mask &= hist.to(device).eq(current_atom_type_idx)



    return stable_real_mask, stable_type_mask





def nearest_ed_values(

    positions: torch.Tensor,

    ed_grid_3d: torch.Tensor,

    grid_origin: torch.Tensor,

    grid_spacing: torch.Tensor,

    grid_shape: torch.Tensor,

) -> torch.Tensor:

    base = (positions - grid_origin.view(1, 3)) / grid_spacing.view(1, 3).clamp_min(1e-6)

    idx = base.round().long()

    for axis in range(3):

        idx[:, axis] = idx[:, axis].clamp_(0, int(grid_shape[axis].item()) - 1)

    return ed_grid_3d[idx[:, 0], idx[:, 1], idx[:, 2]]





def apply_coordinate_hold(

    *,

    g,

    hold_state: dict[int, dict[str, Any]],

    current_frame: int,

    real_mask: torch.Tensor,

    hold_strength: float,

):

    if not hold_state:

        return

    x_t = g.ndata["x_t"]

    expired = []

    blend = float(max(0.0, min(1.0, hold_strength)))

    for atom_idx, state in hold_state.items():

        if current_frame > int(state["until_frame"]):

            expired.append(atom_idx)

            continue

        if atom_idx >= int(real_mask.shape[0]):

            expired.append(atom_idx)

            continue

        target_pos = state["position"].to(device=x_t.device, dtype=x_t.dtype)

        x_t[atom_idx] = blend * target_pos + (1.0 - blend) * x_t[atom_idx]

    for atom_idx in expired:

        hold_state.pop(atom_idx, None)

    g.ndata["x_t"] = x_t





def update_relocated_subgraph(

    model,

    g,

    relocated_indices: list[int],

    *,

    edge_distance_cutoff: float,

):

    if not relocated_indices:

        return



    device = g.device

    atom_mask_idx = int(model.vector_field.mask_idxs["a"])

    charge_mask_idx = int(model.vector_field.mask_idxs["c"])

    edge_mask_idx = int(model.vector_field.mask_idxs["e"])

    no_bond_idx = 0



    atom_rows = torch.tensor(relocated_indices, dtype=torch.long, device=device)

    atom_rows = atom_rows[(atom_rows >= 0) & (atom_rows < g.num_nodes())]

    if int(atom_rows.numel()) == 0:

        return



    g.ndata["a_t"][atom_rows] = one_hot(

        torch.full((atom_rows.shape[0],), atom_mask_idx, dtype=torch.long, device=device),

        num_classes=g.ndata["a_t"].shape[-1],

    ).to(dtype=g.ndata["a_t"].dtype)

    g.ndata["c_t"][atom_rows] = one_hot(

        torch.full((atom_rows.shape[0],), charge_mask_idx, dtype=torch.long, device=device),

        num_classes=g.ndata["c_t"].shape[-1],

    ).to(dtype=g.ndata["c_t"].dtype)



    edge_src, edge_dst = g.edges()

    atom_mask = torch.isin(edge_src, atom_rows) | torch.isin(edge_dst, atom_rows)

    edge_rows = torch.where(atom_mask)[0]

    if int(edge_rows.numel()) > 0:

        edge_src_rows = edge_src[edge_rows]

        edge_dst_rows = edge_dst[edge_rows]

        edge_dist = torch.linalg.norm(g.ndata["x_t"][edge_src_rows] - g.ndata["x_t"][edge_dst_rows], dim=-1)

        edge_token = torch.full((edge_rows.shape[0],), no_bond_idx, dtype=torch.long, device=device)

        edge_token[edge_dist <= float(edge_distance_cutoff)] = edge_mask_idx

        g.edata["e_t"][edge_rows] = one_hot(

            edge_token,

            num_classes=g.edata["e_t"].shape[-1],

        ).to(dtype=g.edata["e_t"].dtype)





def _zero_event(frame: int, reason: str, eligible_real_count: int = 0, eligible_bad_count: int = 0, candidate_pool_size: int = 0):

    return {

        "frame": int(frame),

        "n_relocated": 0,

        "relocated_indices": [],

        "before_ed": [],

        "after_ed": [],

        "atom_symbols": [],

        "target_positions": [],

        "eligible_real_count": int(eligible_real_count),

        "eligible_bad_count": int(eligible_bad_count),

        "candidate_pool_size": int(candidate_pool_size),

        "reason": reason,

    }





def relocate_low_ed_atoms_batch_item(

    *,

    model,

    g,

    batch_idx: int,

    node_batch_idx: torch.Tensor,

    relocate_frame: int,

    atom_type_history: deque[torch.Tensor],

    relocate_cooldown_until: dict[int, int],

    ed_grid: torch.Tensor,

    protein_positions_local: torch.Tensor,

    ed_threshold: float,

    candidate_threshold: float,

    min_separation: float,

    protein_min_distance: float,

    max_relocated: int,

    stable_real_window: int,

    stable_type_window: int,

    neighbor_k: int,

    neighbor_distance_tol: float,

    max_displacement: float,

    gap_radius: float,

    gap_count_weight: float,

    gap_gaussian_sigma: float,

    gap_gaussian_weight: float,

    write_back_positions: bool = True,

) -> dict[str, Any]:

    device = g.device

    graph_global_idx = torch.where(node_batch_idx == int(batch_idx))[0]

    if int(graph_global_idx.numel()) == 0:

        return _zero_event(relocate_frame, "empty_graph")



    x_t = g.ndata["x_t"]

    atom_logits = g.ndata["a_t"][graph_global_idx]



    fake_type_idx = model.n_atom_types - 1 if model.fake_atoms else None

    mask_type_idx = model.vector_field.mask_idxs["a"]

    atom_type_idx = atom_logits.argmax(dim=-1)

    real_mask = build_real_mask(atom_type_idx, mask_type_idx, fake_type_idx)

    local_history = deque((hist.index_select(0, graph_global_idx) for hist in atom_type_history), maxlen=atom_type_history.maxlen)

    stable_real_mask, _ = build_stability_masks(

        local_history,

        atom_type_idx,

        mask_type_idx=mask_type_idx,

        fake_type_idx=fake_type_idx,

        stable_real_window=stable_real_window,

        stable_type_window=stable_type_window,

    )



    blocked_mask = torch.zeros_like(real_mask)

    blocked_atom_indices = [atom_idx for atom_idx, until_frame in relocate_cooldown_until.items() if int(until_frame) >= int(relocate_frame)]

    if blocked_atom_indices:

        blocked_global = torch.tensor(sorted(blocked_atom_indices), dtype=torch.long, device=device)

        blocked_global = blocked_global[(blocked_global >= int(graph_global_idx[0].item())) & (blocked_global <= int(graph_global_idx[-1].item()))]

        if int(blocked_global.numel()) > 0:

            blocked_local = torch.searchsorted(graph_global_idx, blocked_global)

            keep = (blocked_local >= 0) & (blocked_local < graph_global_idx.shape[0]) & graph_global_idx[blocked_local].eq(blocked_global)

            blocked_local = blocked_local[keep]

            if int(blocked_local.numel()) > 0:

                blocked_mask[blocked_local] = True



    eligible_real_mask = real_mask & (~blocked_mask) & stable_real_mask

    real_idx = torch.where(real_mask)[0]

    if int(real_idx.numel()) == 0:

        return _zero_event(relocate_frame, "no_real_atoms")



    eligible_idx = torch.where(eligible_real_mask)[0]

    if int(eligible_idx.numel()) == 0:

        return _zero_event(relocate_frame, "no_real_atoms_after_filters")



    graph_x = x_t.index_select(0, graph_global_idx)

    ed_grid_3d = ed_grid[int(batch_idx), 0]

    grid_origin = model.ed_grid_origin_xyz.to(device=device, dtype=graph_x.dtype)

    grid_spacing = model.ed_grid_spacing_xyz.to(device=device, dtype=graph_x.dtype)

    grid_shape = model.ed_grid_shape_xyz.to(device=device)



    eligible_pos = graph_x.index_select(0, eligible_idx)

    atom_ed = nearest_ed_values(eligible_pos, ed_grid_3d, grid_origin, grid_spacing, grid_shape)

    bad_mask = atom_ed < float(ed_threshold)

    bad_idx = eligible_idx[bad_mask]

    bad_ed = atom_ed[bad_mask]

    if int(bad_idx.numel()) == 0:

        return _zero_event(

            relocate_frame,

            "no_low_ed_real_atoms",

            eligible_real_count=int(eligible_idx.numel()),

        )



    local_neighbor_counts = torch.zeros((bad_idx.shape[0],), dtype=torch.long, device=device)

    order = torch.argsort(bad_ed, descending=False)

    if int(order.numel()) > int(max_relocated):

        order = order[: int(max_relocated)]

    bad_idx = bad_idx[order]

    bad_ed = bad_ed[order]

    local_neighbor_counts = local_neighbor_counts[order]



    coords = model.ed_grid_coords_xyz.to(device=device, dtype=graph_x.dtype)

    support_mask = ed_grid_3d.reshape(-1) >= float(candidate_threshold)

    candidate_coords = coords[support_mask]

    candidate_ed = ed_grid_3d.reshape(-1)[support_mask]

    if int(candidate_coords.shape[0]) == 0:

        return _zero_event(

            relocate_frame,

            "no_high_ed_grid_points",

            eligible_real_count=int(eligible_idx.numel()),

            eligible_bad_count=int(bad_mask.sum().item()),

        )



    protein_dist_min = None

    if protein_positions_local.numel() > 0:

        protein_positions_local = protein_positions_local.to(device=device, dtype=graph_x.dtype)

        dist_to_protein = torch.cdist(candidate_coords, protein_positions_local)

        protein_dist_min = dist_to_protein.min(dim=1).values

        keep = protein_dist_min >= float(protein_min_distance)

        candidate_coords = candidate_coords[keep]

        candidate_ed = candidate_ed[keep]

        protein_dist_min = protein_dist_min[keep]

    if int(candidate_coords.shape[0]) == 0:

        return _zero_event(

            relocate_frame,

            "no_candidates_after_protein_filter",

            eligible_real_count=int(eligible_idx.numel()),

            eligible_bad_count=int(bad_mask.sum().item()),

        )



    real_dist_all = None

    if int(real_idx.numel()) > 0:

        real_dist_all = torch.cdist(candidate_coords, graph_x.index_select(0, real_idx))



    taken = torch.zeros((candidate_coords.shape[0],), dtype=torch.bool, device=device)

    relocated_indices: list[int] = []

    before_ed: list[float] = []

    after_ed: list[float] = []

    atom_symbols: list[str] = []

    target_positions: list[list[float]] = []

    chosen_positions: list[torch.Tensor] = []

    anchor_idx = torch.where(real_mask)[0]



    for bad_rank, (atom_idx, atom_ed_value) in enumerate(zip(bad_idx.tolist(), bad_ed.tolist())):

        cur = graph_x[atom_idx].view(1, 3)

        cur_dist = torch.cdist(candidate_coords, cur).squeeze(1)

        valid_mask = ~taken

        if max_displacement > 0:

            valid_mask &= cur_dist <= float(max_displacement)



        if real_dist_all is not None and int(real_idx.numel()) > 1:

            self_col = torch.where(real_idx == int(atom_idx))[0]

            if int(self_col.numel()) == 1:

                other_cols = torch.ones((real_idx.shape[0],), dtype=torch.bool, device=device)

                other_cols[int(self_col.item())] = False

                other_real_dist = real_dist_all[:, other_cols]

                other_real_min = other_real_dist.min(dim=1).values

                valid_mask &= other_real_min >= float(min_separation)

                if gap_radius > 0:

                    candidate_gap_counts = (other_real_dist < float(gap_radius)).sum(dim=1).to(dtype=graph_x.dtype)

                else:

                    candidate_gap_counts = torch.zeros((candidate_coords.shape[0],), dtype=graph_x.dtype, device=device)

                if gap_gaussian_sigma > 0:

                    candidate_gap_kernel = torch.exp(-torch.square(other_real_dist / float(gap_gaussian_sigma))).sum(dim=1)

                else:

                    candidate_gap_kernel = torch.zeros((candidate_coords.shape[0],), dtype=graph_x.dtype, device=device)

            else:

                other_real_min = torch.full((candidate_coords.shape[0],), float("inf"), dtype=graph_x.dtype, device=device)

                candidate_gap_counts = torch.zeros((candidate_coords.shape[0],), dtype=graph_x.dtype, device=device)

                candidate_gap_kernel = torch.zeros((candidate_coords.shape[0],), dtype=graph_x.dtype, device=device)

        else:

            other_real_min = torch.full((candidate_coords.shape[0],), float("inf"), dtype=graph_x.dtype, device=device)

            candidate_gap_counts = torch.zeros((candidate_coords.shape[0],), dtype=graph_x.dtype, device=device)

            candidate_gap_kernel = torch.zeros((candidate_coords.shape[0],), dtype=graph_x.dtype, device=device)



        if chosen_positions:

            chosen_tensor = torch.stack(chosen_positions, dim=0)

            chosen_dist = torch.cdist(candidate_coords, chosen_tensor).min(dim=1).values

            valid_mask &= chosen_dist >= float(min_separation)

        else:

            chosen_dist = None



        neighbor_source_idx = anchor_idx[anchor_idx != int(atom_idx)]

        if int(neighbor_source_idx.numel()) < int(neighbor_k):

            neighbor_source_idx = real_idx[real_idx != int(atom_idx)]



        if int(neighbor_source_idx.numel()) > 0 and neighbor_k > 0 and neighbor_distance_tol > 0:

            neighbor_dist = torch.cdist(cur, graph_x.index_select(0, neighbor_source_idx)).squeeze(0)

            keep_k = min(int(neighbor_k), int(neighbor_source_idx.numel()))

            neighbor_order = torch.argsort(neighbor_dist, descending=False)[:keep_k]

            neighbor_idx = neighbor_source_idx[neighbor_order]

            neighbor_target_dist = neighbor_dist[neighbor_order]

            candidate_neighbor_dist = torch.cdist(candidate_coords, graph_x.index_select(0, neighbor_idx))

            neighbor_geometry_penalty = (candidate_neighbor_dist - neighbor_target_dist.view(1, -1)).abs().mean(dim=1)

            valid_mask &= neighbor_geometry_penalty <= float(neighbor_distance_tol)

        else:

            neighbor_geometry_penalty = torch.zeros((candidate_coords.shape[0],), dtype=graph_x.dtype, device=device)



        if not bool(valid_mask.any().item()):

            continue



        score = candidate_ed.clone()

        score = score - 0.04 * cur_dist

        score = score - 0.60 * neighbor_geometry_penalty

        score = score + 0.03 * other_real_min

        if protein_dist_min is not None:

            score = score + 0.03 * protein_dist_min

        if chosen_dist is not None:

            score = score + 0.02 * chosen_dist

        score = score - float(gap_count_weight) * candidate_gap_counts

        score = score - float(gap_gaussian_weight) * candidate_gap_kernel

        score = score - 0.02 * float(local_neighbor_counts[bad_rank].item())

        score = score.masked_fill(~valid_mask, -1e9)

        best = int(torch.argmax(score).item())

        if not bool(valid_mask[best].item()):

            continue



        global_atom_idx = int(graph_global_idx[atom_idx].item())

        if write_back_positions:

            x_t[global_atom_idx] = candidate_coords[best]

        graph_x[atom_idx] = candidate_coords[best]

        taken[best] = True

        relocated_indices.append(global_atom_idx)

        before_ed.append(float(atom_ed_value))

        after_ed.append(float(candidate_ed[best].item()))

        atom_symbols.append(str(model.atom_type_map[int(atom_type_idx[atom_idx].item())]))

        target_positions.append([float(v) for v in candidate_coords[best].detach().cpu().tolist()])

        chosen_positions.append(candidate_coords[best])



    if write_back_positions:

        g.ndata["x_t"] = x_t

    return {

        "frame": int(relocate_frame),

        "n_relocated": int(len(relocated_indices)),

        "relocated_indices": relocated_indices,

        "before_ed": before_ed,

        "after_ed": after_ed,

        "atom_symbols": atom_symbols,

        "target_positions": target_positions,

        "eligible_real_count": int(eligible_idx.numel()),

        "eligible_bad_count": int(bad_mask.sum().item()),

        "candidate_pool_size": int(candidate_coords.shape[0]),

        "reason": "ok" if relocated_indices else "no_valid_candidates_after_scoring",

    }





def _record_traj_frame(g, traj_frames):

    for feat in traj_frames.keys():

        base_feat = feat.replace("_1_pred", "")

        if base_feat == "e":

            data_src = g.edata

            split_sizes = g.batch_num_edges()

        else:

            data_src = g.ndata

            split_sizes = g.batch_num_nodes()

        split_sizes = split_sizes.detach().cpu().tolist()

        if feat.endswith("_1_pred"):

            frame = data_src[feat].detach().cpu()

        else:

            frame = data_src[f"{base_feat}_t"].detach().cpu()

        traj_frames[feat].append(torch.split(frame, split_sizes))





def _reshape_traj_frames(g, traj_frames):

    reshaped = []

    for mol_idx in range(g.batch_size):

        molecule_dict = {}

        for feat, frames in traj_frames.items():

            feat_traj = [frames[frame_idx][mol_idx] for frame_idx in range(len(frames))]

            molecule_dict[feat] = torch.stack(feat_traj)

        reshaped.append(molecule_dict)

    return reshaped





def ctmc_step_with_guided_x1(

    *,

    vf,

    g,

    s_i: torch.Tensor,

    t_i: torch.Tensor,

    alpha_t_i: torch.Tensor,

    alpha_s_i: torch.Tensor,

    alpha_t_prime_i: torch.Tensor,

    node_batch_idx: torch.Tensor,

    edge_batch_idx: torch.Tensor,

    upper_edge_mask: torch.Tensor,

    stochasticity: float | None,

    high_confidence_threshold: float | None,

    last_step: bool,

    prev_dst_dict: dict | None,

    ed_grid: torch.Tensor,

    guidance_indices: list[int] | None,

    guidance_targets: list[list[float]] | None,

    guidance_strength: float,

):

    device = g.device

    if stochasticity is None:

        eta = vf.eta

    else:

        eta = stochasticity



    if high_confidence_threshold is None:

        hc_thresh = vf.hc_thresh

    else:

        hc_thresh = high_confidence_threshold



    dst_dict = vf(

        g,

        t=torch.full((g.batch_size,), t_i, device=device),

        node_batch_idx=node_batch_idx,

        upper_edge_mask=upper_edge_mask,

        apply_softmax=True,

        remove_com=not vf.use_ed_frame,

        prev_dst_dict=prev_dst_dict,

        ed_grid=ed_grid,

    )



    x_1 = dst_dict["x"]

    if guidance_indices and guidance_targets:

        idx_tensor = torch.tensor(guidance_indices, dtype=torch.long, device=device)

        target_tensor = torch.tensor(guidance_targets, dtype=x_1.dtype, device=device)

        blend = float(max(0.0, min(1.0, guidance_strength)))

        x_1 = x_1.clone()

        x_1[idx_tensor] = (1.0 - blend) * x_1[idx_tensor] + blend * target_tensor

        dst_dict = dict(dst_dict)

        dst_dict["x"] = x_1



    dt = s_i - t_i

    x_t = g.ndata["x_t"]

    vf_x = vf.vector_field(x_t, x_1, alpha_t_i[0], alpha_t_prime_i[0])

    g.ndata["x_t"] = x_t + dt * vf_x

    g.ndata["x_1_pred"] = x_1.detach().clone()



    for feat_idx, feat in enumerate(vf.canonical_feat_order):

        if feat == "x":

            continue



        if feat == "e":

            data_src = g.edata

        else:

            data_src = g.ndata



        xt = data_src[f"{feat}_t"].argmax(-1)

        if feat == "e":

            xt = xt[upper_edge_mask]



        p_s_1 = dst_dict[feat]

        temperature = vf.cat_temp_func(t_i)

        p_s_1 = F.softmax(torch.log(p_s_1) / temperature, dim=-1)



        if vf.dfm_type == "campbell":

            xt, x_1_sampled = vf.campbell_step(

                p_1_given_t=p_s_1,

                xt=xt,

                stochasticity=eta,

                hc_thresh=hc_thresh,

                alpha_t=alpha_t_i[feat_idx],

                alpha_t_prime=alpha_t_prime_i[feat_idx],

                dt=dt,

                batch_size=g.batch_size,

                batch_num_nodes=g.batch_num_edges() // 2 if feat == "e" else g.batch_num_nodes(),

                n_classes=vf.n_cat_feats[feat] + 1,

                mask_index=vf.mask_idxs[feat],

                last_step=last_step,

                batch_idx=edge_batch_idx[upper_edge_mask] if feat == "e" else node_batch_idx,

            )

        elif vf.dfm_type == "gat":

            x_1_sampled = torch.cat([p_s_1, torch.zeros_like(p_s_1[:, :1])], dim=-1)

            xt = vf.gat_step(

                p_1_given_t=p_s_1,

                xt=xt,

                alpha_t=alpha_t_i[feat_idx],

                alpha_t_prime=alpha_t_prime_i[feat_idx],

                forward_weight=vf.forward_weight_func(t_i),

                dt=dt,

                batch_size=g.batch_size,

                batch_num_nodes=g.batch_num_edges() // 2 if feat == "e" else g.batch_num_nodes(),

                n_classes=vf.n_cat_feats[feat] + 1,

                mask_index=vf.mask_idxs[feat],

                batch_idx=edge_batch_idx[upper_edge_mask] if feat == "e" else node_batch_idx,

            )

        else:

            raise ValueError(f"Unsupported dfm_type for guided x1 step: {vf.dfm_type}")



        if feat == "e":

            e_t = torch.zeros_like(g.edata["e_t"])

            e_t[upper_edge_mask] = xt

            e_t[~upper_edge_mask] = xt

            xt = e_t



            e_1_sampled = torch.zeros_like(g.edata["e_t"])

            e_1_sampled[upper_edge_mask] = x_1_sampled

            e_1_sampled[~upper_edge_mask] = x_1_sampled

            x_1_sampled = e_1_sampled



        data_src[f"{feat}_t"] = xt

        data_src[f"{feat}_1_pred"] = x_1_sampled



    return g, dst_dict





def integrate_ctmc_with_midstep_relocation(

    *,

    model,

    g: dgl.DGLGraph,

    node_batch_idx: torch.Tensor,

    edge_batch_idx: torch.Tensor,

    upper_edge_mask: torch.Tensor,

    n_timesteps: int,

    ed_grid: torch.Tensor,

    protein_positions_local_list: list[torch.Tensor],

    visualize: bool,

    stochasticity: float | None,

    high_confidence_threshold: float | None,

    relocate_schedule: dict[int, int],

    ed_threshold: float,

    candidate_threshold: float,

    min_separation: float,

    protein_min_distance: float,

    stable_real_window: int,

    stable_type_window: int,

    neighbor_k: int,

    neighbor_distance_tol: float,

    max_displacement: float,

    gap_radius: float,

    gap_count_weight: float,

    gap_gaussian_sigma: float,

    gap_gaussian_weight: float,

    hold_frames: int,

    hold_strength: float,

    relocate_cooldown: int,

    edge_distance_cutoff: float,

    relocate_mode: str,

    x1_guidance_strength: float,

) -> tuple[dgl.DGLGraph, list[dict[str, Any]] | None, list[dict[str, Any]]]:

    vf = model.vector_field

    t = torch.linspace(0, 1, n_timesteps, device=g.device)

    alpha_t = vf.interpolant_scheduler.alpha_t(t)

    alpha_t_prime = vf.interpolant_scheduler.alpha_t_prime(t)



    for feat in vf.canonical_feat_order:

        data_src = g.edata if feat == "e" else g.ndata

        data_src[f"{feat}_t"] = data_src[f"{feat}_0"]



    traj_frames = None

    if visualize:

        traj_frames = {feat: [] for feat in vf.canonical_feat_order}

        for feat in vf.canonical_feat_order:

            traj_frames[f"{feat}_1_pred"] = []

        _record_traj_frame(g, traj_frames)



    max_history = max(int(stable_real_window), int(stable_type_window), 1)

    atom_type_history: deque[torch.Tensor] = deque(maxlen=max_history)

    relocate_cooldown_until: dict[int, int] = {}

    hold_state: dict[int, dict[str, Any]] = {}

    relocation_events_per_sample: list[list[dict[str, Any]]] = [[] for _ in range(g.batch_size)]

    protein_positions_local_list = [

        pos.to(device=g.device, dtype=g.ndata["x_0"].dtype) if pos is not None else g.ndata["x_0"].new_zeros((0, 3))

        for pos in protein_positions_local_list

    ]



    dst_dict = None

    for s_idx in range(1, t.shape[0]):

        s_i = t[s_idx]

        t_i = t[s_idx - 1]

        alpha_t_i = alpha_t[s_idx - 1]

        alpha_s_i = alpha_t[s_idx]

        alpha_t_prime_i = alpha_t_prime[s_idx - 1]

        last_step = bool(s_idx == t.shape[0] - 1)



        atom_type_idx = g.ndata["a_t"].argmax(dim=-1)

        real_mask = build_real_mask(

            atom_type_idx,

            model.vector_field.mask_idxs["a"],

            model.n_atom_types - 1 if model.fake_atoms else None,

        )

        if hold_state:

            apply_coordinate_hold(

                g=g,

                hold_state=hold_state,

                current_frame=int(s_idx),

                real_mask=real_mask,

                hold_strength=hold_strength,

            )



        atom_type_history.append(atom_type_idx.detach().clone())

        stage_max_relocated = relocate_schedule.get(int(s_idx))

        guidance_indices: list[int] = []

        guidance_targets: list[list[float]] = []

        if stage_max_relocated is not None and int(stage_max_relocated) > 0:

            relocated_global_indices: list[int] = []

            relocated_targets: list[list[float]] = []

            for batch_idx in range(g.batch_size):

                relocation_event = relocate_low_ed_atoms_batch_item(

                    model=model,

                    g=g,

                    batch_idx=batch_idx,

                    node_batch_idx=node_batch_idx,

                    relocate_frame=int(s_idx),

                    atom_type_history=atom_type_history,

                    relocate_cooldown_until=relocate_cooldown_until,

                    ed_grid=ed_grid,

                    protein_positions_local=protein_positions_local_list[batch_idx],

                    ed_threshold=ed_threshold,

                    candidate_threshold=candidate_threshold,

                    min_separation=min_separation,

                    protein_min_distance=protein_min_distance,

                    max_relocated=int(stage_max_relocated),

                    stable_real_window=stable_real_window,

                    stable_type_window=stable_type_window,

                    neighbor_k=neighbor_k,

                    neighbor_distance_tol=neighbor_distance_tol,

                    max_displacement=max_displacement,

                    gap_radius=gap_radius,

                    gap_count_weight=gap_count_weight,

                    gap_gaussian_sigma=gap_gaussian_sigma,

                    gap_gaussian_weight=gap_gaussian_weight,

                    write_back_positions=(relocate_mode == "xt"),

                )

                relocation_events_per_sample[batch_idx].append(relocation_event)

                if int(relocation_event["n_relocated"]) > 0:

                    relocated_global_indices.extend(relocation_event["relocated_indices"])

                    relocated_targets.extend(relocation_event["target_positions"])



            if relocate_mode == "x1":

                guidance_indices = relocated_global_indices

                guidance_targets = relocated_targets



        if relocate_mode == "x1":

            g, dst_dict = ctmc_step_with_guided_x1(

                vf=vf,

                g=g,

                s_i=s_i,

                t_i=t_i,

                alpha_t_i=alpha_t_i,

                alpha_s_i=alpha_s_i,

                alpha_t_prime_i=alpha_t_prime_i,

                node_batch_idx=node_batch_idx,

                edge_batch_idx=edge_batch_idx,

                upper_edge_mask=upper_edge_mask,

                stochasticity=stochasticity,

                high_confidence_threshold=high_confidence_threshold,

                last_step=last_step,

                prev_dst_dict=dst_dict,

                ed_grid=ed_grid,

                guidance_indices=guidance_indices,

                guidance_targets=guidance_targets,

                guidance_strength=x1_guidance_strength,

            )

            if guidance_indices:

                update_relocated_subgraph(

                    model,

                    g,

                    guidance_indices,

                    edge_distance_cutoff=edge_distance_cutoff,

                )

                dst_dict = None

        else:

            g, dst_dict = vf.step(

                g,

                s_i,

                t_i,

                alpha_t_i,

                alpha_s_i,

                alpha_t_prime_i,

                node_batch_idx,

                edge_batch_idx,

                upper_edge_mask,

                cat_temp_func=vf.cat_temp_func,

                forward_weight_func=vf.forward_weight_func,

                prev_dst_dict=dst_dict,

                dfm_type=vf.dfm_type,

                stochasticity=stochasticity,

                high_confidence_threshold=high_confidence_threshold,

                last_step=last_step,

                ed_grid=ed_grid,

            )



        if relocate_mode == "xt" and stage_max_relocated is not None and int(stage_max_relocated) > 0:

            relocated_global_indices = []

            relocated_targets = []

            for events in relocation_events_per_sample:

                if events and int(events[-1]["frame"]) == int(s_idx) and int(events[-1]["n_relocated"]) > 0:

                    relocated_global_indices.extend(events[-1]["relocated_indices"])

                    relocated_targets.extend(events[-1]["target_positions"])

            if relocated_global_indices:

                update_relocated_subgraph(

                    model,

                    g,

                    relocated_global_indices,

                    edge_distance_cutoff=edge_distance_cutoff,

                )

                dst_dict = None

                for atom_idx, target_pos in zip(relocated_global_indices, relocated_targets):

                    relocate_cooldown_until[int(atom_idx)] = int(s_idx) + int(relocate_cooldown)

                    if hold_frames > 0:

                        hold_state[int(atom_idx)] = {

                            "position": torch.tensor(target_pos, dtype=g.ndata["x_t"].dtype, device=g.ndata["x_t"].device),

                            "until_frame": int(s_idx) + int(hold_frames),

                        }



        if traj_frames is not None:

            _record_traj_frame(g, traj_frames)



    for feat in vf.canonical_feat_order:

        data_src = g.edata if feat == "e" else g.ndata

        data_src[f"{feat}_1"] = data_src[f"{feat}_t"]



    reshaped_traj_frames = _reshape_traj_frames(g, traj_frames) if traj_frames is not None else None

    relocation_infos = []

    for events in relocation_events_per_sample:

        flattened_indices = [int(atom_idx) for event in events for atom_idx in event["relocated_indices"]]

        flattened_before = [float(value) for event in events for value in event["before_ed"]]

        flattened_after = [float(value) for event in events for value in event["after_ed"]]

        relocation_infos.append(

            {

                "triggered": bool(events),

                "n_relocation_events": int(len(events)),

                "n_successful_relocation_events": int(sum(1 for event in events if int(event["n_relocated"]) > 0)),

                "n_relocated": int(len(flattened_indices)),

                "relocated_indices": flattened_indices,

                "before_ed": flattened_before,

                "after_ed": flattened_after,

                "relocation_frames": [int(event["frame"]) for event in events],

                "relocation_events": events,

            }

        )

    return g, reshaped_traj_frames, relocation_infos
