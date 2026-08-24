from torch.distributions import Exponential

from scipy.optimize import linear_sum_assignment

import numpy as np

import torch

from torch.nn.functional import softmax, one_hot

import dgl

from stage3.utils.dirflow import simplex_proj





def build_grid_coords(

    grid_shape,

    grid_origin,

    grid_spacing,

    *,

    device=None,

    dtype=torch.float32,

):

    if device is None:

        device = grid_origin.device if torch.is_tensor(grid_origin) else None

    origin = torch.as_tensor(grid_origin, dtype=dtype, device=device)

    spacing = torch.as_tensor(grid_spacing, dtype=dtype, device=device)

    shape = tuple(int(v) for v in grid_shape)

    axes = [

        origin[axis] + torch.arange(shape[axis], device=device, dtype=dtype) * spacing[axis]

        for axis in range(3)

    ]

    return torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(-1, 3)





def log1p_ed_gaussian_stats(

    ed_grid: torch.Tensor,

    grid_coords: torch.Tensor,

    *,

    cov_eps: float = 1.0e-4,

):

    squeeze = False

    if ed_grid.ndim == 3:

        ed_grid = ed_grid.unsqueeze(0)

        squeeze = True

    if ed_grid.ndim != 4:

        raise ValueError(f"Expected ed_grid with shape [D,H,W] or [B,D,H,W], got {tuple(ed_grid.shape)}")



    flat_coords = grid_coords.to(device=ed_grid.device, dtype=ed_grid.dtype)

    weights = torch.log1p(ed_grid.clamp_min(0.0)).reshape(ed_grid.shape[0], -1)

    mass = weights.sum(dim=1, keepdim=True).clamp_min(1.0e-8)

    mu = weights @ flat_coords / mass

    centered = flat_coords.unsqueeze(0) - mu.unsqueeze(1)

    cov = torch.einsum('bv,bvi,bvj->bij', weights, centered, centered) / mass.unsqueeze(-1)

    eye = torch.eye(3, device=ed_grid.device, dtype=ed_grid.dtype).unsqueeze(0)

    cov = cov + eye * float(cov_eps)



    if squeeze:

        return mu[0], cov[0]

    return mu, cov





def sample_gaussian_points(mu: torch.Tensor, cov: torch.Tensor, n_points: int) -> torch.Tensor:

    chol = torch.linalg.cholesky(cov)

    eps = torch.randn((n_points, mu.shape[-1]), device=mu.device, dtype=mu.dtype)

    return eps @ chol.transpose(-1, -2) + mu.unsqueeze(0)





def sample_batched_gaussian_points(

    mu: torch.Tensor,

    cov: torch.Tensor,

    node_batch_idx: torch.Tensor,

) -> torch.Tensor:

    if mu.ndim != 2 or cov.ndim != 3:

        raise ValueError(

            f"Expected mu with shape [B,3] and cov with shape [B,3,3], got {tuple(mu.shape)} and {tuple(cov.shape)}"

        )

    chol = torch.linalg.cholesky(cov)

    eps = torch.randn((node_batch_idx.shape[0], mu.shape[-1]), device=mu.device, dtype=mu.dtype)

    chol_nodes = chol.index_select(0, node_batch_idx.to(torch.long))

    mu_nodes = mu.index_select(0, node_batch_idx.to(torch.long))

    return torch.einsum('nij,nj->ni', chol_nodes, eps) + mu_nodes





def _load_sklearn_gmm_classes():

    from sklearn.mixture import BayesianGaussianMixture, GaussianMixture



    return GaussianMixture, BayesianGaussianMixture





def _farthest_point_sampling_np(coords: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:

    n = int(coords.shape[0])

    if n <= k:

        return coords.copy()

    selected = np.empty((k,), dtype=np.int64)

    selected[0] = int(rng.integers(0, n))

    min_d2 = ((coords - coords[selected[0]]) ** 2).sum(axis=1)

    for i in range(1, k):

        idx = int(np.argmax(min_d2))

        selected[i] = idx

        d2 = ((coords - coords[idx]) ** 2).sum(axis=1)

        min_d2 = np.minimum(min_d2, d2)

    return coords[selected]





def _allocate_counts_np(weights: np.ndarray, n_points: int) -> np.ndarray:

    weights = np.asarray(weights, dtype=np.float64)

    weights = np.clip(weights, 0.0, None)

    if weights.sum() <= 0:

        weights = np.ones_like(weights)

    weights = weights / weights.sum()

    raw = weights * float(n_points)

    counts = np.floor(raw).astype(np.int64)

    remainder = int(n_points - counts.sum())

    if remainder > 0:

        frac_order = np.argsort(-(raw - counts))

        counts[frac_order[:remainder]] += 1

    return counts





def _sample_gaussian_block_np(

    mean: np.ndarray,

    cov: np.ndarray,

    n_points: int,

    rng: np.random.Generator,

    *,

    min_dist_a: float | None = None,

    max_attempt_factor: int = 40,

) -> np.ndarray:

    if n_points <= 0:

        return np.zeros((0, 3), dtype=np.float32)

    cov = np.asarray(cov, dtype=np.float64)

    mean = np.asarray(mean, dtype=np.float64)

    out = []

    attempts = 0

    max_attempts = max(n_points * max_attempt_factor, 100)

    chol = np.linalg.cholesky(cov)

    while len(out) < n_points and attempts < max_attempts:

        z = rng.normal(size=(max(n_points - len(out), 4), 3))

        cand = z @ chol.T + mean.reshape(1, 3)

        for p in cand:

            if min_dist_a is not None and out:

                d = np.linalg.norm(np.asarray(out) - p.reshape(1, 3), axis=1)

                if float(d.min()) < float(min_dist_a):

                    continue

            out.append(p.astype(np.float32))

            if len(out) >= n_points:

                break

        attempts += 1

    if len(out) < n_points:

        z = rng.normal(size=(n_points - len(out), 3))

        out.extend((z @ chol.T + mean.reshape(1, 3)).astype(np.float32))

    return np.asarray(out, dtype=np.float32)





def _weight_values_np(ed_values: np.ndarray, tau: float, mode: str) -> np.ndarray:

    ed_values = np.asarray(ed_values, dtype=np.float64)

    if mode == "uniform":

        w = np.ones_like(ed_values)

    elif mode == "raw":

        w = np.clip(ed_values, 1.0e-8, None)

    elif mode == "log1p":

        w = np.log1p(np.clip(ed_values, 0.0, None))

    elif mode == "excess":

        w = np.clip(ed_values - float(tau), 1.0e-8, None)

    else:

        raise ValueError(f"Unsupported ed-gmm weight_mode: {mode}")

    total = float(w.sum())

    if total <= 0:

        return np.ones_like(ed_values) / float(max(len(ed_values), 1))

    return w / total





def _prepare_fit_points_np(

    support_coords: np.ndarray,

    support_values: np.ndarray,

    tau: float,

    weight_mode: str,

    fit_points: int,

    rng: np.random.Generator,

) -> np.ndarray:

    n = int(support_coords.shape[0])

    if n == 0:

        return support_coords

    if weight_mode == "uniform":

        if n <= fit_points:

            return support_coords

        idx = rng.choice(n, size=fit_points, replace=False)

        return support_coords[idx]

    probs = _weight_values_np(support_values, tau=tau, mode=weight_mode)

    size = max(min(fit_points, max(n, 512)), min(n, 512))

    idx = rng.choice(n, size=size, replace=True, p=probs)

    return support_coords[idx]





def _build_adaptive_ed_support_np(

    ed_grid: np.ndarray,

    build_threshold: float,

    min_support_points: int,

) -> tuple[np.ndarray, float]:

    

    ed_grid = np.asarray(ed_grid)

    positive_mask = np.isfinite(ed_grid) & (ed_grid > 0.0)

    n_positive = int(positive_mask.sum())

    if n_positive < 2:

        raise ValueError(

            "ed-gmm requires at least two finite positive-density voxels; "

            f"found {n_positive}."

        )



    threshold = float(build_threshold)

    support_mask = positive_mask & (ed_grid > threshold)

    target_count = min(max(2, int(min_support_points)), n_positive)

    if int(support_mask.sum()) >= target_count:

        return support_mask, threshold



    positive_values = ed_grid[positive_mask]

    kth_largest = np.partition(positive_values, n_positive - target_count)[

        n_positive - target_count

    ]

    threshold = float(np.nextafter(kth_largest, -np.inf))

    support_mask = positive_mask & (ed_grid > threshold)

    return support_mask, threshold





def _regularize_cov_np(cov: np.ndarray, cov_scale: float, cov_eps: float) -> np.ndarray:

    cov = np.asarray(cov, dtype=np.float64)

    cov = cov * float(cov_scale)

    cov = cov + np.eye(3, dtype=np.float64) * float(cov_eps)

    return cov





def _k_from_n_atoms(n_atoms: int, max_components: int, component_atom_ratio: float) -> int:

    return max(2, min(int(max_components), int(round(float(n_atoms) / float(component_atom_ratio)))))





def _infer_grid_origin_spacing_np(grid_coords: np.ndarray, grid_shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:

    coords = np.asarray(grid_coords, dtype=np.float32).reshape(*grid_shape, 3)

    origin = coords[0, 0, 0].astype(np.float32)

    spacing = np.ones((3,), dtype=np.float32)

    for axis in range(3):

        if grid_shape[axis] > 1:

            idx0 = [0, 0, 0]

            idx1 = [0, 0, 0]

            idx1[axis] = 1

            spacing[axis] = float(coords[tuple(idx1)][axis] - coords[tuple(idx0)][axis])

    return origin, spacing





def _sample_grid_trilinear_np(

    grid: np.ndarray,

    points_xyz: np.ndarray,

    origin_xyz: np.ndarray,

    spacing_xyz: np.ndarray,

) -> np.ndarray:

    grid = np.asarray(grid, dtype=np.float32)

    points = np.asarray(points_xyz, dtype=np.float32)

    origin = np.asarray(origin_xyz, dtype=np.float32)

    spacing = np.asarray(spacing_xyz, dtype=np.float32)

    spacing = np.where(np.abs(spacing) < 1.0e-6, 1.0, spacing)

    base = (points - origin.reshape(1, 3)) / spacing.reshape(1, 3)

    max_idx = np.asarray(grid.shape, dtype=np.float32) - 1.0

    base = np.clip(base, 0.0, max_idx.reshape(1, 3))



    lo = np.floor(base).astype(np.int64)

    hi = np.minimum(lo + 1, np.asarray(grid.shape, dtype=np.int64) - 1)

    frac = base - lo.astype(np.float32)



    x0, y0, z0 = lo[:, 0], lo[:, 1], lo[:, 2]

    x1, y1, z1 = hi[:, 0], hi[:, 1], hi[:, 2]

    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]



    c000 = grid[x0, y0, z0]

    c100 = grid[x1, y0, z0]

    c010 = grid[x0, y1, z0]

    c110 = grid[x1, y1, z0]

    c001 = grid[x0, y0, z1]

    c101 = grid[x1, y0, z1]

    c011 = grid[x0, y1, z1]

    c111 = grid[x1, y1, z1]



    c00 = c000 * (1.0 - fx) + c100 * fx

    c10 = c010 * (1.0 - fx) + c110 * fx

    c01 = c001 * (1.0 - fx) + c101 * fx

    c11 = c011 * (1.0 - fx) + c111 * fx

    c0 = c00 * (1.0 - fy) + c10 * fy

    c1 = c01 * (1.0 - fy) + c11 * fy

    return (c0 * (1.0 - fz) + c1 * fz).astype(np.float32)





def _normalize01_np(values: np.ndarray) -> np.ndarray:

    values = np.asarray(values, dtype=np.float32)

    lo = float(np.nanmin(values)) if values.size else 0.0

    hi = float(np.nanmax(values)) if values.size else 0.0

    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1.0e-8:

        return np.zeros_like(values, dtype=np.float32)

    return ((values - lo) / (hi - lo)).astype(np.float32)





def _select_diverse_clearance_points_np(

    candidates: np.ndarray,

    ed_grid: np.ndarray,

    clearance_grid: np.ndarray | None,

    grid_coords: np.ndarray,

    n_points: int,

    *,

    min_ed: float,

    min_clearance: float,

    min_separation: float,

    ed_weight: float,

    clearance_weight: float,

    spread_weight: float,

) -> np.ndarray:

    if candidates.shape[0] <= n_points:

        return candidates[:n_points].astype(np.float32)



    origin, spacing = _infer_grid_origin_spacing_np(grid_coords, tuple(ed_grid.shape))

    ed_values = _sample_grid_trilinear_np(ed_grid, candidates, origin, spacing)

    if clearance_grid is not None:

        clearance_values = _sample_grid_trilinear_np(clearance_grid, candidates, origin, spacing)

    else:

        clearance_values = np.full((candidates.shape[0],), float(min_clearance), dtype=np.float32)



    hard_mask = ed_values >= float(min_ed)

    if clearance_grid is not None and min_clearance > 0.0:

        hard_mask &= clearance_values >= float(min_clearance)



    pool_idx = np.where(hard_mask)[0]

    if int(pool_idx.size) < int(n_points):

        relaxed_mask = ed_values >= max(0.0, float(min_ed) * 0.75)

        if clearance_grid is not None and min_clearance > 0.0:

            relaxed_mask &= clearance_values >= max(0.0, float(min_clearance) * 0.75)

        pool_idx = np.where(relaxed_mask)[0]

    if int(pool_idx.size) < int(n_points):

        pool_idx = np.arange(candidates.shape[0], dtype=np.int64)



    pool = candidates[pool_idx]

    pool_ed = ed_values[pool_idx]

    pool_clearance = clearance_values[pool_idx]

    ed_score = _normalize01_np(pool_ed)

    clearance_score = np.clip(pool_clearance / max(float(min_clearance), 1.0e-6), 0.0, 1.5) / 1.5

    base_score = float(ed_weight) * ed_score + float(clearance_weight) * clearance_score



    selected_local: list[int] = []

    available = np.ones((pool.shape[0],), dtype=bool)

    min_sep = float(min_separation)

    while len(selected_local) < int(n_points) and bool(available.any()):

        avail_idx = np.where(available)[0]

        if not selected_local:

            scores = base_score[avail_idx]

        else:

            selected = pool[np.asarray(selected_local, dtype=np.int64)]

            d = np.linalg.norm(pool[avail_idx, None, :] - selected[None, :, :], axis=-1)

            min_d = d.min(axis=1)

            spread_score = np.clip(min_d / max(min_sep * 3.0, 1.0e-6), 0.0, 1.0)

            scores = base_score[avail_idx] + float(spread_weight) * spread_score

        best = int(avail_idx[int(np.argmax(scores))])

        selected_local.append(best)



        d_to_best = np.linalg.norm(pool - pool[best].reshape(1, 3), axis=1)

        suppress = d_to_best < min_sep

        available[suppress] = False

        available[best] = False



        if not available.any() and len(selected_local) < int(n_points) and min_sep > 0.05:

            min_sep *= 0.85

            selected = pool[np.asarray(selected_local, dtype=np.int64)]

            d = np.linalg.norm(pool[:, None, :] - selected[None, :, :], axis=-1)

            available = d.min(axis=1) >= min_sep

            available[np.asarray(selected_local, dtype=np.int64)] = False



    if len(selected_local) < int(n_points):

        remaining = np.argsort(-base_score)

        for idx in remaining:

            idx = int(idx)

            if idx not in selected_local:

                selected_local.append(idx)

                if len(selected_local) >= int(n_points):

                    break



    selected = pool[np.asarray(selected_local[: int(n_points)], dtype=np.int64)]

    return selected.astype(np.float32)





@torch.no_grad()

def sample_ed_gmm_points(

    ed_grid: torch.Tensor,

    grid_coords: torch.Tensor,

    n_points: int,

    *,

    method: str = "em",

    weight_mode: str = "uniform",

    build_threshold: float = 1.0,

    cov_scale: float = 0.5,

    max_components: int = 8,

    component_atom_ratio: float = 6.0,

    fit_points: int = 4096,

    min_support_points: int = 16,

    min_dist_a: float = 0.45,

    cov_eps: float = 1.0e-4,

    random_seed: int | None = None,

    protein_clearance_grid: torch.Tensor | None = None,

    diverse_clearance_selection: bool = False,

    diverse_oversample_factor: int = 5,

    diverse_min_ed: float = 0.5,

    diverse_min_clearance: float = 2.2,

    diverse_min_separation: float = 0.75,

    diverse_ed_weight: float = 1.0,

    diverse_clearance_weight: float = 0.35,

    diverse_spread_weight: float = 0.45,

) -> torch.Tensor:

    if n_points <= 0:

        return torch.zeros((0, 3), device=grid_coords.device, dtype=grid_coords.dtype)



    if ed_grid.ndim != 3:

        raise ValueError(f"Expected ed_grid with shape [D,H,W], got {tuple(ed_grid.shape)}")



    device = grid_coords.device

    dtype = grid_coords.dtype

    ed_grid_cpu = ed_grid.detach().to(dtype=torch.float32, device='cpu')

    grid_coords_cpu = grid_coords.detach().to(dtype=torch.float32, device='cpu')



    ed_np = ed_grid_cpu.numpy()

    coords_np = grid_coords_cpu.numpy()

    clearance_np = None

    if protein_clearance_grid is not None:

        clearance_np = protein_clearance_grid.detach().to(dtype=torch.float32, device='cpu').numpy()

    support_mask, effective_threshold = _build_adaptive_ed_support_np(

        ed_np,

        build_threshold=float(build_threshold),

        min_support_points=int(min_support_points),

    )

    support_coords = coords_np[support_mask.reshape(-1)]



    support_values = ed_np[support_mask]

    rng = np.random.default_rng(random_seed)

    fit_coords = _prepare_fit_points_np(

        support_coords,

        support_values,

        tau=effective_threshold,

        weight_mode=str(weight_mode),

        fit_points=int(fit_points),

        rng=rng,

    )

    reg_covar = max(float(cov_eps), 1.0e-8)



    GaussianMixture, BayesianGaussianMixture = _load_sklearn_gmm_classes()

    k = min(

        _k_from_n_atoms(int(n_points), int(max_components), float(component_atom_ratio)),

        max(1, int(fit_coords.shape[0])),

    )



    if str(method) == "em":

        means_init = _farthest_point_sampling_np(fit_coords, k, rng)

        model = GaussianMixture(

            n_components=k,

            covariance_type="full",

            reg_covar=reg_covar,

            means_init=means_init,

            random_state=int(rng.integers(0, 2**31 - 1)),

            max_iter=200,

            init_params="kmeans",

        )

        model.fit(fit_coords)

        weights = np.asarray(model.weights_, dtype=np.float64)

        means = np.asarray(model.means_, dtype=np.float64)

        covs = np.asarray(model.covariances_, dtype=np.float64)

    elif str(method) == "bgmm":

        model = BayesianGaussianMixture(

            n_components=k,

            covariance_type="full",

            reg_covar=reg_covar,

            random_state=int(rng.integers(0, 2**31 - 1)),

            max_iter=300,

            init_params="kmeans",

            weight_concentration_prior_type="dirichlet_process",

            mean_precision_prior=1.0,

        )

        model.fit(fit_coords)

        weights = np.asarray(model.weights_, dtype=np.float64)

        active = weights > 1.0e-3

        if active.sum() == 0:

            active[np.argmax(weights)] = True

        weights = weights[active]

        means = np.asarray(model.means_[active], dtype=np.float64)

        covs = np.asarray(model.covariances_[active], dtype=np.float64)

    else:

        raise ValueError(f"Unsupported ed-gmm method: {method}")



    n_sample = int(n_points)

    if diverse_clearance_selection:

        n_sample = max(int(n_points), int(n_points) * max(1, int(diverse_oversample_factor)))

    alloc = _allocate_counts_np(weights, int(n_sample))

    blocks = []

    for i in range(means.shape[0]):

        cov = _regularize_cov_np(covs[i], cov_scale=float(cov_scale), cov_eps=reg_covar)

        blocks.append(

            _sample_gaussian_block_np(

                means[i],

                cov,

                int(alloc[i]),

                rng,

                min_dist_a=float(min_dist_a),

            )

        )

    out = np.concatenate(blocks, axis=0).astype(np.float32)

    if diverse_clearance_selection:

        out = _select_diverse_clearance_points_np(

            out,

            ed_np,

            clearance_np,

            coords_np,

            int(n_points),

            min_ed=float(diverse_min_ed),

            min_clearance=float(diverse_min_clearance),

            min_separation=float(diverse_min_separation),

            ed_weight=float(diverse_ed_weight),

            clearance_weight=float(diverse_clearance_weight),

            spread_weight=float(diverse_spread_weight),

        )

    return torch.from_numpy(out).to(device=device, dtype=dtype)





@torch.no_grad()

def sample_batched_ed_gmm_points(

    ed_grid: torch.Tensor,

    grid_coords: torch.Tensor,

    node_batch_idx: torch.Tensor,

    *,

    method: str = "em",

    weight_mode: str = "uniform",

    build_threshold: float = 1.0,

    cov_scale: float = 0.5,

    max_components: int = 8,

    component_atom_ratio: float = 6.0,

    fit_points: int = 4096,

    min_support_points: int = 16,

    min_dist_a: float = 0.45,

    cov_eps: float = 1.0e-4,

    seed_offsets: torch.Tensor | None = None,

    protein_clearance_grid: torch.Tensor | None = None,

    diverse_clearance_selection: bool = False,

    diverse_oversample_factor: int = 5,

    diverse_min_ed: float = 0.5,

    diverse_min_clearance: float = 2.2,

    diverse_min_separation: float = 0.75,

    diverse_ed_weight: float = 1.0,

    diverse_clearance_weight: float = 0.35,

    diverse_spread_weight: float = 0.45,

) -> torch.Tensor:

    if ed_grid.ndim != 4:

        raise ValueError(f"Expected ed_grid with shape [B,D,H,W], got {tuple(ed_grid.shape)}")

    batch_size = int(ed_grid.shape[0])

    counts = torch.bincount(node_batch_idx.to(torch.long), minlength=batch_size)

    samples = []

    for batch_idx in range(batch_size):

        n_points = int(counts[batch_idx].item())

        if seed_offsets is None:

            random_seed = 12345 + batch_idx

        else:

            random_seed = 12345 + int(seed_offsets[batch_idx].item())

        sample = sample_ed_gmm_points(

            ed_grid[batch_idx],

            grid_coords,

            n_points,

            method=method,

            weight_mode=weight_mode,

            build_threshold=build_threshold,

            cov_scale=cov_scale,

            max_components=max_components,

            component_atom_ratio=component_atom_ratio,

            fit_points=fit_points,

            min_support_points=min_support_points,

            min_dist_a=min_dist_a,

            cov_eps=cov_eps,

            random_seed=random_seed,

            protein_clearance_grid=(

                protein_clearance_grid[batch_idx] if protein_clearance_grid is not None else None

            ),

            diverse_clearance_selection=diverse_clearance_selection,

            diverse_oversample_factor=diverse_oversample_factor,

            diverse_min_ed=diverse_min_ed,

            diverse_min_clearance=diverse_min_clearance,

            diverse_min_separation=diverse_min_separation,

            diverse_ed_weight=diverse_ed_weight,

            diverse_clearance_weight=diverse_clearance_weight,

            diverse_spread_weight=diverse_spread_weight,

        )

        samples.append(sample)

    return torch.cat(samples, dim=0)



def gaussian(n: int, d: int, std: float = 1.0, simplex_center: bool = False):

    

    p = torch.randn(n, d) * std

    

    if simplex_center:

        p = p + 1/d

    return p





def centered_normal_prior(n: int, d: int, std: float = 4.0):

    

    prior_feat = torch.randn(n, d) * std

    prior_feat = prior_feat - prior_feat.mean(dim=0, keepdim=True)

    return prior_feat



def centered_normal_prior_batched_graph(g: dgl.DGLGraph, node_batch_idx: torch.Tensor, std: float = 4.0):



    n = g.num_nodes()

    prior_sample = torch.randn(n, 3, device=g.device)

    with g.local_scope():

        g.ndata['prior_sample'] = prior_sample

        prior_sample = prior_sample - dgl.readout_nodes(g, feat='prior_sample', op='mean')[node_batch_idx]



    return prior_sample

    





def barycenter_prior(n: int, d: int, blur: float = 0.0):



    p = torch.ones(n,d) / d



    if blur != 0.0:

        p = p + torch.randn_like(p) * blur

        p = simplex_proj(p)



    return p





def biased_simplex_prior(n, d, vertex_prob: float = 0.75, std: float = 0.2, vertex_idx: int = 0):

    

    non_zero_weight = (1 - vertex_prob) / (d - 1)

    mu = torch.ones(d)*non_zero_weight

    mu[vertex_idx] = vertex_prob

    simplex_sample = mu.unsqueeze(0) + torch.randn(n, d)*std

    simplex_sample = softmax(simplex_sample/(1/d), dim=1)

    return simplex_sample



def uniform_simplex_prior(n, d):

    

    exp_dist = Exponential(torch.tensor(1.0))

    sample = exp_dist.sample((n, d))

    sample = sample / sample.sum(dim=1, keepdim=True)

    return sample



def sample_marginal(n: int, d: int, p: torch.Tensor, blur: float = None):

    

    prior_idxs = torch.multinomial(p, n, replacement=True)

    prior_one_hot = one_hot(prior_idxs, num_classes=d).float()



    if blur is not None:

        prior_one_hot = prior_one_hot + torch.randn_like(prior_one_hot) * blur

        prior_one_hot = softmax(prior_one_hot/(1/d), dim=1)



    return prior_one_hot



def sample_p_c_given_a(n: int, d: int, atom_types: torch.Tensor, p_c_given_a: torch.Tensor, blur: float = None):

    

    if p_c_given_a.device != atom_types.device:

        p_c_given_a = p_c_given_a.to(atom_types.device)



    atom_type_idxs = atom_types.argmax(dim=1)

    charge_idxs = torch.multinomial(p_c_given_a[atom_type_idxs], 1, replacement=True).squeeze(-1)



    charge_simplex = one_hot(charge_idxs, num_classes=d).float()



    if blur is not None:

        charge_simplex = charge_simplex + torch.randn_like(charge_simplex) * blur

        charge_simplex = softmax(charge_simplex/(1/d), dim=1)



    return charge_simplex



def ctmc_masked_prior(n: int, d: int):

    

    p = torch.full((n,), fill_value=d)

    p = one_hot(p, num_classes=d+1).float()

    return p



def align_prior(prior_feat: torch.Tensor, dst_feat: torch.Tensor, permutation=False, rigid_body=False, n_alignments: int = 1):

    

    for _ in range(n_alignments):

        if permutation:

            

            cost_mat = torch.cdist(dst_feat, prior_feat, p=2).pow(2)

            _, prior_idx = linear_sum_assignment(cost_mat)



            

            prior_feat = prior_feat[prior_idx]



        if rigid_body:

            

            prior_feat = rigid_alignment(prior_feat, dst_feat)



    return prior_feat



def rigid_alignment(x_0, x_1, pre_centered=False):

    

    d = x_0.shape[1]

    assert x_0.shape == x_1.shape, "x_0 and x_1 must have the same shape"



    

    if pre_centered:

        x_0_mean = torch.zeros(1, d)

        x_1_mean = torch.zeros(1, d)

        x_0_c = x_0

        x_1_c = x_1

    else:

        x_0_mean = x_0.mean(dim=0, keepdim=True)

        x_1_mean = x_1.mean(dim=0, keepdim=True)

        x_0_c = x_0 - x_0_mean

        x_1_c = x_1 - x_1_mean



    

    H = x_0_c.T.mm(x_1_c)

    U, S, V = torch.svd(H)

    

    R = V.mm(U.T)

    

    if pre_centered:

        t = torch.zeros(1, d)

    else:

        t = x_1_mean - R.mm(x_0_mean.T).T 



    

    x_0_aligned = x_0_c.mm(R.T)



    

    x_0_aligned = x_0_aligned + x_0_mean



    

    x_0_aligned = x_0_aligned + t



    return x_0_aligned



def batched_rigid_alignment(x_0, x_1, pre_centered=False):

    

    print('WARNING: batched_rigid_alignment is currently broken (gives incorrect results)')

    assert x_0.shape == x_1.shape, "x_0 and x_1 must have the same shape"



    if len(x_0.shape) == 2:

        n, d = x_0.shape

        b = 1

        x_0 = x_0.unsqueeze(0)

        x_1 = x_1.unsqueeze(0)

         

    elif len(x_0.shape) == 3:

        b, n, d = x_0.shape



    

    if pre_centered:

        x_0_mean = torch.zeros(b, 1, d)

        x_1_mean = torch.zeros(b, 1, d)

        x_0_c = x_0 

        x_1_c = x_1

    else:

        x_0_mean = x_0.mean(dim=1, keepdim=True)

        x_1_mean = x_1.mean(dim=1, keepdim=True)

        x_0_c = x_0 - x_0_mean

        x_1_c = x_1 - x_1_mean



    

    

    

    

    

    H = torch.einsum('bnd,bnm->bdm', x_0_c, x_1_c)    

    

    U, S, V = torch.svd(H)

    

    

    

    

    

    R = torch.einsum('bxy,bjk->bxj', V, U)



    

    if pre_centered:

        t = torch.zeros(b, 1, d)

    else:

        

        

        

        t = x_1_mean - torch.einsum('bxy,bjk->bjy', R, x_0_mean)

        



    

    

    

    

    

    

    x_0_aligned = torch.einsum('bxy,bjk->bxk', x_0_c, R)



    

    x_0_aligned = x_0_aligned + x_0_mean



    

    x_0_aligned = x_0_aligned + t



    return x_0_aligned







train_prior_register = {

    'centered-normal': centered_normal_prior,

    'uniform-simplex': uniform_simplex_prior,

    'biased-simplex': biased_simplex_prior,

    'marginal': sample_marginal,

    'c-given-a': sample_p_c_given_a,

    'gaussian': gaussian,

    'barycenter': barycenter_prior,

    'ctmc': ctmc_masked_prior

}



inference_prior_register = {

    'centered-normal': centered_normal_prior_batched_graph,

    'uniform-simplex': uniform_simplex_prior,

    'biased-simplex': biased_simplex_prior,

    'marginal': sample_marginal,

    'c-given-a': sample_p_c_given_a,

    'gaussian': gaussian,

    'barycenter': barycenter_prior,

    'ctmc': ctmc_masked_prior

}



@torch.no_grad()

def coupled_node_prior(

    dst_dict: dict,

    prior_config: dict,

    *,

    ed_grid: torch.Tensor | None = None,

    ed_grid_coords: torch.Tensor | None = None,

):

    prior_dict = {}



    for feat in dst_dict.keys():



        

        feat_prior_config = prior_config[feat]



        

        dst_feat = dst_dict[feat]



        

        n, d = dst_feat.shape

        prior_type = feat_prior_config['type']



        if feat == 'x' and prior_type in {'ed-log1p-gaussian', 'ed-gmm'}:

            if ed_grid is None or ed_grid_coords is None:

                raise ValueError(f"{prior_type} prior requires ed_grid and ed_grid_coords during training.")

            if prior_type == 'ed-log1p-gaussian':

                mu, cov = log1p_ed_gaussian_stats(

                    ed_grid.to(dst_feat.device, dtype=dst_feat.dtype),

                    ed_grid_coords.to(dst_feat.device, dtype=dst_feat.dtype),

                    **feat_prior_config['kwargs'],

                )

                prior_feat = sample_gaussian_points(mu, cov, n)

            else:

                prior_feat = sample_ed_gmm_points(

                    ed_grid.to(dst_feat.device, dtype=dst_feat.dtype),

                    ed_grid_coords.to(dst_feat.device, dtype=dst_feat.dtype),

                    n,

                    **feat_prior_config['kwargs'],

                )

        else:

            prior_fn = train_prior_register[prior_type]

            args = [n, d]



            

            

            if feat == 'c' and prior_type == 'c-given-a':

                args.append(prior_dict['a'])



            prior_feat = prior_fn(*args, **feat_prior_config['kwargs'])



        

        align_enabled = bool(feat_prior_config.get('align', False))

        permutation = bool(feat_prior_config.get('align_permutation', align_enabled))

        rigid_body = bool(feat_prior_config.get('align_rigid_body', feat == 'x' and align_enabled))

        if permutation or rigid_body:

            prior_feat = align_prior(prior_feat, dst_feat, permutation=permutation, rigid_body=rigid_body)



        prior_dict[feat] = prior_feat



    return prior_dict



def edge_prior(upper_edge_mask: torch.Tensor, edge_prior_config: dict, explicit_aromaticity: bool = False):



    n_upper_edges = upper_edge_mask.sum().item()

    prior_fn = train_prior_register[edge_prior_config['type']]



    n_non_mask_bond_types = 5 if explicit_aromaticity else 4

    upper_edge_prior = prior_fn(n_upper_edges, n_non_mask_bond_types, **edge_prior_config['kwargs'])



    edge_prior = torch.zeros(upper_edge_mask.shape[0], upper_edge_prior.shape[1])

    edge_prior[upper_edge_mask] = upper_edge_prior

    edge_prior[~upper_edge_mask] = upper_edge_prior

    return edge_prior

