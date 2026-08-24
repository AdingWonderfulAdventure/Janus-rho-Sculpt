from __future__ import annotations



import csv

from dataclasses import dataclass

from pathlib import Path

from typing import Sequence



import dgl

import torch

import torch.nn.functional as F





BOND_VALENCE = torch.tensor([0.0, 1.0, 2.0, 3.0, 1.5, 0.0], dtype=torch.float32)

DEFAULT_PRIOR_ROOT = Path(__file__).resolve().parents[2] / "data" / "priors"

DEFAULT_BOND_PRIOR_PATH = DEFAULT_PRIOR_ROOT / "bond_priors" / "pb_dg_bond_bounds_gen206_stage2cfg1p5_shell_20260621.csv"

DEFAULT_ANGLE_PRIOR_PATH = DEFAULT_PRIOR_ROOT / "angle_priors" / "pb_dg_angle_bounds_gen206_stage2cfg1p5_shell_20260621.csv"





@dataclass

class FinalChemCorrectionConfig:

    enabled: bool = False

    last_steps: int = 20

    valence_repair: bool = True

    bond_length_spring: bool = True

    nonbonded_repulsion: bool = True

    angle13_spring: bool = True

    planarity: bool = True

    kekule_ring_planarity: bool = True

    severe_close_fake_repair: bool = True

    fragment_reconnect: bool = True

    risk_carbon: bool = True

    valence_iters: int = 2

    bond_iters: int = 2

    repel_iters: int = 1

    angle_iters: int = 1

    planarity_iters: int = 1

    fragment_max_add_edges: int = 1

    bond_step: float = 0.18

    repel_step: float = 0.12

    angle_step: float = 0.08

    plane_step: float = 0.04

    ring_plane_step: float = 0.08

    fragment_move_step: float = 0.12

    severe_close_ratio: float = 0.8

    severe_close_max_fake_atoms: int = -1

    bond_prior_path: str | None = None

    angle_prior_path: str | None = None





def _one_hot(idx: torch.Tensor, num_classes: int) -> torch.Tensor:

    return F.one_hot(idx.to(torch.long).clamp(min=0, max=num_classes - 1), num_classes=num_classes).to(torch.float32)





def _active_bond(edge_type: torch.Tensor) -> torch.Tensor:

    

    

    return (edge_type > 0) & (edge_type < 4)





def _safe_unit(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

    dist = torch.linalg.norm(delta, dim=-1).clamp_min(1e-6)

    return delta / dist.unsqueeze(-1), dist





def _row_float(row: dict[str, str], key: str, default: float) -> float:

    try:

        value = row.get(key)

        if value is None or value == "":

            return float(default)

        return float(value)

    except Exception:

        return float(default)





def _scatter_pair_delta(num_nodes: int, edge_index: torch.Tensor, move_src_to_dst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

    src, dst = edge_index

    delta = move_src_to_dst.new_zeros((num_nodes, 3))

    weight = move_src_to_dst.new_zeros((num_nodes,))

    delta.index_add_(0, src, move_src_to_dst)

    delta.index_add_(0, dst, -move_src_to_dst)

    ones = torch.ones((edge_index.size(1),), dtype=move_src_to_dst.dtype, device=move_src_to_dst.device)

    weight.index_add_(0, src, ones)

    weight.index_add_(0, dst, ones)

    return delta, weight





def _components(num_nodes: int, edge_index: torch.Tensor, edge_type: torch.Tensor, real_mask: torch.Tensor) -> list[list[int]]:

    real_nodes = [int(i) for i in torch.nonzero(real_mask, as_tuple=False).flatten().detach().cpu().tolist()]

    real_set = set(real_nodes)

    adj = {idx: [] for idx in real_nodes}

    active = torch.nonzero(_active_bond(edge_type), as_tuple=False).flatten().detach().cpu().tolist()

    for edge_id in active:

        a = int(edge_index[0, edge_id].item())

        b = int(edge_index[1, edge_id].item())

        if a in real_set and b in real_set:

            adj[a].append(b)

            adj[b].append(a)

    seen: set[int] = set()

    comps: list[list[int]] = []

    for node in real_nodes:

        if node in seen:

            continue

        stack = [node]

        seen.add(node)

        comp = []

        while stack:

            cur = stack.pop()

            comp.append(cur)

            for nbr in adj[cur]:

                if nbr not in seen:

                    seen.add(nbr)

                    stack.append(nbr)

        comps.append(comp)

    return comps





def _ring_nodes_and_bridges(num_nodes: int, edge_index: torch.Tensor, edge_type: torch.Tensor, real_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

    device = edge_type.device

    active_ids = torch.nonzero(_active_bond(edge_type), as_tuple=False).flatten().detach().cpu().tolist()

    real = set(int(i) for i in torch.nonzero(real_mask, as_tuple=False).flatten().detach().cpu().tolist())

    adj: list[list[tuple[int, int]]] = [[] for _ in range(num_nodes)]

    active_set: set[int] = set()

    for edge_id in active_ids:

        a = int(edge_index[0, edge_id].item())

        b = int(edge_index[1, edge_id].item())

        if a not in real or b not in real:

            continue

        active_set.add(edge_id)

        adj[a].append((b, edge_id))

        adj[b].append((a, edge_id))



    disc = [-1] * num_nodes

    low = [0] * num_nodes

    parent_edge = [-1] * num_nodes

    bridges: set[int] = set()

    time = 0



    def dfs(node: int) -> None:

        nonlocal time

        disc[node] = low[node] = time

        time += 1

        for nbr, edge_id in adj[node]:

            if disc[nbr] < 0:

                parent_edge[nbr] = edge_id

                dfs(nbr)

                low[node] = min(low[node], low[nbr])

                if low[nbr] > disc[node]:

                    bridges.add(edge_id)

            elif edge_id != parent_edge[node]:

                low[node] = min(low[node], disc[nbr])



    for node in real:

        if disc[node] < 0:

            dfs(node)



    bridge_mask = torch.zeros((edge_type.numel(),), dtype=torch.bool, device=device)

    if bridges:

        bridge_mask[torch.tensor(sorted(bridges), dtype=torch.long, device=device)] = True

    ring_edge_ids = sorted(active_set - bridges)

    ring_nodes = torch.zeros((num_nodes,), dtype=torch.bool, device=device)

    if ring_edge_ids:

        ids = torch.tensor(ring_edge_ids, dtype=torch.long, device=device)

        ring_nodes[edge_index[0, ids]] = True

        ring_nodes[edge_index[1, ids]] = True

    return ring_nodes, bridge_mask





def _kekule_sp2_cycles(

    num_nodes: int,

    edge_index: torch.Tensor,

    edge_type: torch.Tensor,

    real_mask: torch.Tensor,

    *,

    max_size: int = 6,

) -> list[tuple[int, ...]]:

    active_ids = torch.nonzero(_active_bond(edge_type), as_tuple=False).flatten().detach().cpu().tolist()

    real = set(int(i) for i in torch.nonzero(real_mask, as_tuple=False).flatten().detach().cpu().tolist())

    adj: list[list[int]] = [[] for _ in range(num_nodes)]

    edge_lookup: dict[tuple[int, int], int] = {}

    for edge_id in active_ids:

        a = int(edge_index[0, edge_id].item())

        b = int(edge_index[1, edge_id].item())

        if a not in real or b not in real or a == b:

            continue

        adj[a].append(b)

        adj[b].append(a)

        edge_lookup[(min(a, b), max(a, b))] = edge_id



    cycles: dict[tuple[int, ...], tuple[int, ...]] = {}



    def add_cycle(path: list[int]) -> None:

        if len(path) not in {5, 6}:

            return

        edge_ids = []

        for i, a in enumerate(path):

            b = path[(i + 1) % len(path)]

            edge_id = edge_lookup.get((min(a, b), max(a, b)))

            if edge_id is None:

                return

            edge_ids.append(edge_id)

        ring_edge = edge_type[torch.tensor(edge_ids, dtype=torch.long, device=edge_type.device)]

        double_count = int((ring_edge == 2).sum().item())

        

        

        if len(path) == 5 and double_count < 2:

            return

        if len(path) == 6 and double_count < 2:

            return

        key = tuple(sorted(path))

        cycles.setdefault(key, tuple(path))



    def dfs(start: int, cur: int, path: list[int]) -> None:

        if len(path) > max_size:

            return

        for nbr in adj[cur]:

            if nbr == start:

                add_cycle(path)

                continue

            if nbr in path or nbr < start:

                continue

            if len(path) >= max_size:

                continue

            dfs(start, nbr, [*path, nbr])



    for start in range(num_nodes):

        if start not in real or len(adj[start]) < 2:

            continue

        dfs(start, start, [start])

    return list(cycles.values())





class FinalChemPriorTables:

    def __init__(self, atom_type_map: Sequence[str], n_atom_types: int, device: torch.device, bond_path: str | None, angle_path: str | None) -> None:

        self.atom_type_map = list(atom_type_map)

        self.n_atom_types = int(n_atom_types)

        self.device = device

        self.bond_target = self._default_bond_target().to(device=device)

        self.bond_lower = (self.bond_target * 0.78).to(device=device)

        self.bond_upper = (self.bond_target * 1.22).to(device=device)

        self.bond_has_prior = torch.zeros_like(self.bond_target, dtype=torch.bool, device=device)

        self.angle13_target = torch.zeros((self.n_atom_types, self.n_atom_types, self.n_atom_types), dtype=torch.float32, device=device)

        self.angle13_lower = torch.zeros_like(self.angle13_target)

        self.angle13_upper = torch.zeros_like(self.angle13_target)

        self.angle13_has_prior = torch.zeros_like(self.angle13_target, dtype=torch.bool)

        self._symbol_to_idx = {str(symbol): idx for idx, symbol in enumerate(self.atom_type_map[: self.n_atom_types])}

        self._load_bond_csv(Path(bond_path) if bond_path else DEFAULT_BOND_PRIOR_PATH)

        self._load_angle_csv(Path(angle_path) if angle_path else DEFAULT_ANGLE_PRIOR_PATH)



    def _default_bond_target(self) -> torch.Tensor:

        covalent = {

            "C": 0.76,

            "N": 0.71,

            "O": 0.66,

            "F": 0.57,

            "P": 1.07,

            "S": 1.05,

            "Cl": 1.02,

            "Br": 1.20,

            "I": 1.39,

        }

        out = torch.zeros((self.n_atom_types, self.n_atom_types, 5), dtype=torch.float32)

        for i in range(self.n_atom_types):

            for j in range(self.n_atom_types):

                ri = float(covalent.get(self.atom_type_map[i], 0.0)) if i < len(self.atom_type_map) else 0.0

                rj = float(covalent.get(self.atom_type_map[j], 0.0)) if j < len(self.atom_type_map) else 0.0

                single = ri + rj

                out[i, j, 1] = single

                out[i, j, 2] = single * 0.88

                out[i, j, 3] = single * 0.78

                out[i, j, 4] = single * 0.91

        return out



    def _load_bond_csv(self, path: Path) -> None:

        if not path.is_file():

            return

        bond_name_to_idx = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3, "AROMATIC": 4}

        with path.open(newline="", encoding="utf-8") as handle:

            for row in csv.DictReader(handle):

                parts = str(row.get("bond_label", "")).split("-")

                if len(parts) != 3:

                    continue

                left = self._symbol_to_idx.get(parts[0])

                bond_idx = bond_name_to_idx.get(parts[1])

                right = self._symbol_to_idx.get(parts[2])

                if left is None or right is None or bond_idx is None:

                    continue

                lower_bound = _row_float(row, "lower_bound_median_A", 0.0)

                upper_bound = _row_float(row, "upper_bound_median_A", 0.0)

                if lower_bound > 0.0 and upper_bound > 0.0:

                    target = 0.5 * (lower_bound + upper_bound)

                else:

                    target = _row_float(row, "observed_distance_median_A", _row_float(row, "upper_bound_median_A", 0.0))

                lower = lower_bound if lower_bound > 0.0 else _row_float(row, "pb_invalid_if_distance_lt_median_A", target * 0.78)

                upper = upper_bound if upper_bound > 0.0 else _row_float(row, "pb_invalid_if_distance_gt_median_A", target * 1.22)

                if target <= 0.0:

                    continue

                for a, b in ((left, right), (right, left)):

                    self.bond_target[a, b, bond_idx] = float(target)

                    self.bond_lower[a, b, bond_idx] = float(lower)

                    self.bond_upper[a, b, bond_idx] = float(upper)

                    self.bond_has_prior[a, b, bond_idx] = True



    def _load_angle_csv(self, path: Path) -> None:

        if not path.is_file():

            return

        with path.open(newline="", encoding="utf-8") as handle:

            for row in csv.DictReader(handle):

                parts = str(row.get("angle_label", "")).split("-")

                if len(parts) != 3:

                    continue

                left = self._symbol_to_idx.get(parts[0])

                center = self._symbol_to_idx.get(parts[1])

                right = self._symbol_to_idx.get(parts[2])

                if left is None or center is None or right is None:

                    continue

                lower_bound = _row_float(row, "lower_bound_median_A", 0.0)

                upper_bound = _row_float(row, "upper_bound_median_A", 0.0)

                if lower_bound > 0.0 and upper_bound > 0.0:

                    target = 0.5 * (lower_bound + upper_bound)

                else:

                    target = _row_float(row, "observed_distance_median_A", _row_float(row, "upper_bound_median_A", 0.0))

                lower = lower_bound if lower_bound > 0.0 else _row_float(row, "pb_invalid_if_distance_lt_median_A", target * 0.75)

                upper = upper_bound if upper_bound > 0.0 else _row_float(row, "pb_invalid_if_distance_gt_median_A", target * 1.25)

                if target <= 0.0:

                    continue

                for a, b in ((left, right), (right, left)):

                    self.angle13_target[a, center, b] = float(target)

                    self.angle13_lower[a, center, b] = float(lower)

                    self.angle13_upper[a, center, b] = float(upper)

                    self.angle13_has_prior[a, center, b] = True





class FinalChemCorrector:

    def __init__(

        self,

        *,

        atom_type_map: Sequence[str],

        charge_values: Sequence[int] | None,

        n_atom_types: int,

        n_bond_types: int,

        fake_atoms: bool,

        config: FinalChemCorrectionConfig,

    ) -> None:

        self.atom_type_map = list(atom_type_map)

        self.n_atom_types = int(n_atom_types)

        self.n_bond_types = int(n_bond_types)

        self.fake_atoms = bool(fake_atoms)

        self.config = config

        self.carbon_idx = self.atom_type_map.index("C") if "C" in self.atom_type_map else 0

        self.neutral_charge_idx = None

        if charge_values is not None:

            charge_list = [int(value) for value in charge_values]

            if 0 in charge_list:

                self.neutral_charge_idx = int(charge_list.index(0))



        max_valence = {

            "C": 4.2,

            "N": 3.2,

            "O": 2.2,

            "F": 1.2,

            "P": 5.2,

            "S": 6.2,

            "Cl": 1.2,

            "Br": 1.2,

            "I": 1.2,

        }

        hetero = {"N", "O", "P", "S"}

        halogen = {"F", "Cl", "Br", "I"}

        caps = []

        het = []

        halo = []

        for idx in range(self.n_atom_types):

            symbol = self.atom_type_map[idx] if idx < len(self.atom_type_map) else ""

            caps.append(float(max_valence.get(symbol, 0.0)))

            het.append(symbol in hetero)

            halo.append(symbol in halogen)

        self.max_valence = torch.tensor(caps, dtype=torch.float32)

        self.hetero_mask = torch.tensor(het, dtype=torch.bool)

        self.halogen_mask = torch.tensor(halo, dtype=torch.bool)

        self._prior_tables: dict[torch.device, FinalChemPriorTables] = {}

        self.stats: dict[str, float] = {}



    def reset_stats(self) -> None:

        self.stats = {}



    def get_stats(self) -> dict[str, float]:

        return dict(self.stats)



    def _add_stat(self, rule: str, key: str, value: int | float = 1) -> None:

        stat_key = f"{rule}_{key}"

        self.stats[stat_key] = float(self.stats.get(stat_key, 0.0)) + float(value)



    def _record_delta(

        self,

        rule: str,

        *,

        before_atom: torch.Tensor | None = None,

        after_atom: torch.Tensor | None = None,

        before_edge: torch.Tensor | None = None,

        after_edge: torch.Tensor | None = None,

        before_pos: torch.Tensor | None = None,

        after_pos: torch.Tensor | None = None,

    ) -> None:

        self._add_stat(rule, "calls", 1)

        atom_changes = 0

        edge_changes = 0

        pos_delta_sum = 0.0

        pos_changed = False

        if before_atom is not None and after_atom is not None:

            atom_changes = int((before_atom != after_atom).sum().item())

        if before_edge is not None and after_edge is not None:

            edge_changes = int((before_edge != after_edge).sum().item())

        if before_pos is not None and after_pos is not None:

            delta = torch.linalg.norm(after_pos - before_pos, dim=-1)

            pos_changed = bool((delta > 1e-5).any())

            pos_delta_sum = float(delta.sum().item())

        if atom_changes > 0 or edge_changes > 0 or pos_changed:

            self._add_stat(rule, "mol_triggers", 1)

            if atom_changes > 0:

                self._add_stat(rule, "atom_changes", atom_changes)

            if edge_changes > 0:

                self._add_stat(rule, "edge_changes", edge_changes)

            if pos_delta_sum > 0.0:

                self._add_stat(rule, "pos_delta_sum", pos_delta_sum)



    def _priors(self, device: torch.device) -> FinalChemPriorTables:

        if device not in self._prior_tables:

            self._prior_tables[device] = FinalChemPriorTables(

                self.atom_type_map,

                self.n_atom_types,

                device,

                self.config.bond_prior_path,

                self.config.angle_prior_path,

            )

        return self._prior_tables[device]



    def __call__(

        self,

        g: dgl.DGLGraph,

        node_batch_idx: torch.Tensor,

        upper_edge_mask: torch.Tensor,

        *,

        step_index: int,

        n_timesteps: int,

        force: bool = False,

        allow_severe_fake: bool = True,

    ) -> dgl.DGLGraph:

        if not self.config.enabled:

            return g

        if (not force) and int(step_index) < max(1, int(n_timesteps) - int(self.config.last_steps)):

            return g

        if "x_t" not in g.ndata or "a_t" not in g.ndata or "e_t" not in g.edata:

            return g



        atom_idx = g.ndata["a_t"].argmax(dim=-1).to(torch.long)

        edge_idx = g.edata["e_t"][upper_edge_mask].argmax(dim=-1).to(torch.long)

        atom_idx, edge_idx, pos, changed_nodes, _changed_edges = self._correct_batch(

            g,

            node_batch_idx,

            upper_edge_mask,

            atom_idx,

            edge_idx,

            g.ndata["x_t"],

            step_index=step_index,

            n_timesteps=n_timesteps,

            allow_severe_fake=allow_severe_fake,

        )



        g.ndata["x_t"] = pos.to(device=g.device, dtype=g.ndata["x_t"].dtype)

        if self.neutral_charge_idx is not None and "c_t" in g.ndata and bool(changed_nodes.any()):

            charge_idx = g.ndata["c_t"].argmax(dim=-1).to(torch.long)

            charge_idx[changed_nodes] = int(self.neutral_charge_idx)

            g.ndata["c_t"] = _one_hot(charge_idx, int(g.ndata["c_t"].shape[-1])).to(

                device=g.device,

                dtype=g.ndata["c_t"].dtype,

            )



        g.ndata["a_t"] = _one_hot(atom_idx, int(g.ndata["a_t"].shape[-1])).to(device=g.device, dtype=g.ndata["a_t"].dtype)

        edge_onehot = _one_hot(edge_idx, int(g.edata["e_t"].shape[-1])).to(device=g.device, dtype=g.edata["e_t"].dtype)

        g.edata["e_t"][upper_edge_mask] = edge_onehot

        g.edata["e_t"][~upper_edge_mask] = edge_onehot

        return g



    def correct_endpoint(

        self,

        g: dgl.DGLGraph,

        dst_dict: dict[str, torch.Tensor],

        node_batch_idx: torch.Tensor,

        upper_edge_mask: torch.Tensor,

        *,

        step_index: int,

        n_timesteps: int,

    ) -> dict[str, torch.Tensor]:

        if not self.config.enabled:

            return dst_dict

        if int(step_index) < max(1, int(n_timesteps) - int(self.config.last_steps)):

            return dst_dict

        if "x" not in dst_dict or "a" not in dst_dict or "e" not in dst_dict:

            return dst_dict



        atom_idx = dst_dict["a"].argmax(dim=-1).to(torch.long)

        edge_idx = dst_dict["e"].argmax(dim=-1).to(torch.long)

        atom_idx, edge_idx, pos, changed_nodes, changed_edges = self._correct_batch(

            g,

            node_batch_idx,

            upper_edge_mask,

            atom_idx,

            edge_idx,

            dst_dict["x"],

            step_index=step_index,

            n_timesteps=n_timesteps,

            allow_severe_fake=False,

        )



        out = dict(dst_dict)

        out["x"] = pos.to(device=dst_dict["x"].device, dtype=dst_dict["x"].dtype)

        if bool(changed_nodes.any()):

            atom_onehot = _one_hot(atom_idx[changed_nodes], int(dst_dict["a"].shape[-1])).to(

                device=dst_dict["a"].device,

                dtype=dst_dict["a"].dtype,

            )

            out["a"] = dst_dict["a"].clone()

            out["a"][changed_nodes] = atom_onehot

        if bool(changed_edges.any()):

            edge_onehot = _one_hot(edge_idx[changed_edges], int(dst_dict["e"].shape[-1])).to(

                device=dst_dict["e"].device,

                dtype=dst_dict["e"].dtype,

            )

            out["e"] = dst_dict["e"].clone()

            out["e"][changed_edges] = edge_onehot

        if self.neutral_charge_idx is not None and "c" in dst_dict and bool(changed_nodes.any()):

            charge_idx = dst_dict["c"].argmax(dim=-1).to(torch.long)

            charge_idx[changed_nodes] = int(self.neutral_charge_idx)

            out["c"] = _one_hot(charge_idx, int(dst_dict["c"].shape[-1])).to(device=dst_dict["c"].device, dtype=dst_dict["c"].dtype)

        return out



    def _correct_batch(

        self,

        g: dgl.DGLGraph,

        node_batch_idx: torch.Tensor,

        upper_edge_mask: torch.Tensor,

        atom_idx: torch.Tensor,

        edge_idx: torch.Tensor,

        pos: torch.Tensor,

        *,

        step_index: int,

        n_timesteps: int,

        allow_severe_fake: bool,

    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        upper_edge_index = torch.stack(g.edges(), dim=0)[:, upper_edge_mask]

        atom_idx = atom_idx.clone()

        edge_idx = edge_idx.clone()

        pos = pos.clone()

        changed_nodes = torch.zeros_like(atom_idx, dtype=torch.bool)

        changed_edges = torch.zeros_like(edge_idx, dtype=torch.bool)

        if int(upper_edge_index.numel()) == 0:

            return atom_idx, edge_idx, pos, changed_nodes, changed_edges



        priors = self._priors(g.device)

        real_mask = atom_idx != int(self.n_atom_types)

        if self.fake_atoms:

            real_mask = real_mask & (atom_idx != int(self.n_atom_types - 1))



        for mol_id in range(int(g.batch_size)):

            node_ids = torch.nonzero(node_batch_idx == mol_id, as_tuple=False).flatten()

            if int(node_ids.numel()) <= 1:

                continue

            node_min = int(node_ids.min().item())

            node_max = int(node_ids.max().item())

            local_edge_mask = (

                (upper_edge_index[0] >= node_min)

                & (upper_edge_index[0] <= node_max)

                & (upper_edge_index[1] >= node_min)

                & (upper_edge_index[1] <= node_max)

            )

            local_edge_ids = torch.nonzero(local_edge_mask, as_tuple=False).flatten()

            if int(local_edge_ids.numel()) == 0:

                continue

            edge_global = upper_edge_index.index_select(1, local_edge_ids)

            edge_local = edge_global - node_min

            local_atom = atom_idx.index_select(0, node_ids)

            original_local_atom = local_atom.clone()

            local_real = real_mask.index_select(0, node_ids)

            local_edge = edge_idx.index_select(0, local_edge_ids)

            original_local_edge = local_edge.clone()

            local_pos = pos.index_select(0, node_ids)



            if self.config.fragment_reconnect:

                before_edge = local_edge.clone()

                before_pos = local_pos.clone()

                local_edge, local_pos = self._reconnect_fragments(local_atom, local_edge, edge_local, local_real, local_pos, priors)

                self._record_delta(

                    "fragment_reconnect",

                    before_edge=before_edge,

                    after_edge=local_edge,

                    before_pos=before_pos,

                    after_pos=local_pos,

                )

            if self.config.risk_carbon:

                before_atom = local_atom.clone()

                before_edge = local_edge.clone()

                local_atom, local_edge = self._risk_carbon(local_atom, local_edge, edge_local, local_real)

                self._record_delta(

                    "risk_carbon",

                    before_atom=before_atom,

                    after_atom=local_atom,

                    before_edge=before_edge,

                    after_edge=local_edge,

                )

            if self.config.valence_repair:

                before_edge = local_edge.clone()

                local_edge = self._repair_valence(local_atom, local_edge, edge_local, local_real, local_pos, priors)

                self._record_delta("valence_repair", before_edge=before_edge, after_edge=local_edge)

            for _ in range(max(0, int(self.config.bond_iters))):

                if self.config.bond_length_spring:

                    before_pos = local_pos.clone()

                    local_pos = self._bond_length_spring(local_atom, local_edge, edge_local, local_real, local_pos, priors)

                    self._record_delta("bond_length_spring", before_pos=before_pos, after_pos=local_pos)

            for _ in range(max(0, int(self.config.angle_iters))):

                if self.config.angle13_spring:

                    before_pos = local_pos.clone()

                    local_pos = self._angle13_spring(local_atom, local_edge, edge_local, local_real, local_pos, priors)

                    self._record_delta("angle13_spring", before_pos=before_pos, after_pos=local_pos)

            for _ in range(max(0, int(self.config.repel_iters))):

                if self.config.nonbonded_repulsion:

                    before_pos = local_pos.clone()

                    local_pos = self._nonbonded_repulsion(local_atom, local_edge, edge_local, local_real, local_pos, priors)

                    self._record_delta("nonbonded_repulsion", before_pos=before_pos, after_pos=local_pos)

            for _ in range(max(0, int(self.config.planarity_iters))):

                if self.config.planarity:

                    before_pos = local_pos.clone()

                    local_pos = self._planarity(local_edge, edge_local, local_real, local_pos)

                    self._record_delta("planarity", before_pos=before_pos, after_pos=local_pos)

                if self.config.kekule_ring_planarity:

                    before_pos = local_pos.clone()

                    local_pos = self._kekule_ring_planarity(local_edge, edge_local, local_real, local_pos)

                    self._record_delta("kekule_ring_planarity", before_pos=before_pos, after_pos=local_pos)

            if (

                allow_severe_fake

                and

                self.config.severe_close_fake_repair

                and self.fake_atoms

                and int(step_index) >= int(n_timesteps) - 1

            ):

                before_atom = local_atom.clone()

                before_edge = local_edge.clone()

                local_atom, local_edge, local_real = self._severe_close_fake_repair(

                    local_atom,

                    local_edge,

                    edge_local,

                    local_real,

                    local_pos,

                    priors,

                )

                self._record_delta(

                    "severe_close_fake_repair",

                    before_atom=before_atom,

                    after_atom=local_atom,

                    before_edge=before_edge,

                    after_edge=local_edge,

                )



            atom_idx[node_ids] = local_atom

            edge_idx[local_edge_ids] = local_edge

            pos[node_ids] = local_pos

            changed_nodes[node_ids] = local_atom != original_local_atom

            changed_edges[local_edge_ids] = local_edge != original_local_edge



        return atom_idx, edge_idx, pos, changed_nodes, changed_edges



    def _target_bond_length(self, atom_pair: torch.Tensor, edge: torch.Tensor, priors: FinalChemPriorTables) -> torch.Tensor:

        src, dst = atom_pair

        edge = edge.clamp(0, min(4, self.n_bond_types - 1))

        src = src.clamp(0, self.n_atom_types - 1)

        dst = dst.clamp(0, self.n_atom_types - 1)

        return priors.bond_target[src, dst, edge]



    def _target_bond_lower(self, atom_pair: torch.Tensor, edge: torch.Tensor, priors: FinalChemPriorTables) -> torch.Tensor:

        src, dst = atom_pair

        edge = edge.clamp(0, min(4, self.n_bond_types - 1))

        src = src.clamp(0, self.n_atom_types - 1)

        dst = dst.clamp(0, self.n_atom_types - 1)

        return priors.bond_lower[src, dst, edge]



    def _valence(self, num_nodes: int, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:

        vals = BOND_VALENCE.to(device=edge_type.device, dtype=torch.float32)[edge_type.clamp(0, 5)]

        out = vals.new_zeros((num_nodes,))

        active = _active_bond(edge_type)

        if bool(active.any()):

            ids = torch.nonzero(active, as_tuple=False).flatten()

            out.index_add_(0, edge_index[0, ids], vals[ids])

            out.index_add_(0, edge_index[1, ids], vals[ids])

        return out



    def _repair_valence(self, atom: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor, pos: torch.Tensor, priors: FinalChemPriorTables) -> torch.Tensor:

        out = edge.clone()

        caps = self.max_valence.to(device=atom.device, dtype=torch.float32)[atom.clamp(0, self.n_atom_types - 1)]

        caps = torch.where(real_mask, caps, torch.zeros_like(caps))

        halo = self.halogen_mask.to(device=atom.device)[atom.clamp(0, self.n_atom_types - 1)]

        for _ in range(max(0, int(self.config.valence_iters))):

            val = self._valence(int(atom.numel()), edge_index, out)

            overflow = (val - caps).clamp_min(0.0)

            bad = overflow > 0.05

            if not bool(bad.any()):

                break

            active = _active_bond(out)

            if not bool(active.any()):

                break

            src, dst = edge_index

            

            edge_bad = active & (out > 1) & (bad[src] | bad[dst]) & real_mask[src] & real_mask[dst]

            if not bool(edge_bad.any()):

                _ring_nodes, bridge_mask = _ring_nodes_and_bridges(int(atom.numel()), edge_index, out, real_mask)

                edge_bad = active & (out == 1) & (~bridge_mask) & (bad[src] | bad[dst]) & real_mask[src] & real_mask[dst]

            if not bool(edge_bad.any()):

                break

            ids = torch.nonzero(edge_bad, as_tuple=False).flatten()

            dist = torch.linalg.norm(pos[dst[ids]] - pos[src[ids]], dim=-1)

            target = self._target_bond_length(torch.stack([atom[src[ids]], atom[dst[ids]]], dim=0), out[ids], priors)

            score = overflow[src[ids]] + overflow[dst[ids]] + 0.15 * out[ids].to(torch.float32)

            score = score + 0.5 * (dist - target.to(pos.dtype)).clamp_min(0.0)

            score = score + 0.8 * (halo[src[ids]] | halo[dst[ids]]).to(score.dtype)

            pick = ids[int(torch.argmax(score).item())]

            if int(out[pick].item()) > 1:

                out[pick] = torch.clamp(out[pick] - 1, min=1)

            else:

                out[pick] = 0

        return out



    def _risk_carbon(self, atom: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        out_atom = atom.clone()

        out_edge = edge.clone()

        active = _active_bond(out_edge)

        if not bool(active.any()):

            return out_atom, out_edge

        src, dst = edge_index

        ids = torch.nonzero(active & real_mask[src] & real_mask[dst], as_tuple=False).flatten()

        if int(ids.numel()) == 0:

            return out_atom, out_edge

        ring_nodes, _bridge_mask = _ring_nodes_and_bridges(int(atom.numel()), edge_index, out_edge, real_mask)

        hetero = self.hetero_mask.to(device=atom.device)[atom.clamp(0, self.n_atom_types - 1)]

        halo = self.halogen_mask.to(device=atom.device)[atom.clamp(0, self.n_atom_types - 1)]

        val = self._valence(int(atom.numel()), edge_index, out_edge)

        caps = self.max_valence.to(device=atom.device, dtype=torch.float32)[atom.clamp(0, self.n_atom_types - 1)]

        rewrite = torch.zeros_like(real_mask)

        for edge_id in ids.detach().cpu().tolist():

            a = int(src[edge_id].item())

            b = int(dst[edge_id].item())

            risky_pair = (bool(hetero[a]) and bool(hetero[b])) or (bool(halo[a]) and bool(hetero[b])) or (bool(halo[b]) and bool(hetero[a]))

            if risky_pair:

                if bool(halo[a]) and not bool(halo[b]):

                    chosen = a

                elif bool(halo[b]) and not bool(halo[a]):

                    chosen = b

                else:

                    chosen = a if float(val[a].item()) >= float(val[b].item()) else b

                rewrite[chosen] = True

            if bool(halo[a]) and float(val[a].item()) > 1.2:

                rewrite[a] = True

            if bool(halo[b]) and float(val[b].item()) > 1.2:

                rewrite[b] = True

        over = (val - caps) > 1.0

        rewrite = rewrite | (over & real_mask & hetero)

        rewrite = rewrite & (~ring_nodes)

        out_atom[rewrite] = int(self.carbon_idx)

        return out_atom, out_edge



    def _bond_length_spring(self, atom: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor, pos: torch.Tensor, priors: FinalChemPriorTables) -> torch.Tensor:

        active = _active_bond(edge) & real_mask[edge_index[0]] & real_mask[edge_index[1]]

        if not bool(active.any()):

            return pos

        ids = torch.nonzero(active, as_tuple=False).flatten()

        src = edge_index[0, ids]

        dst = edge_index[1, ids]

        target = self._target_bond_length(torch.stack([atom[src], atom[dst]], dim=0), edge[ids], priors).to(device=pos.device, dtype=pos.dtype)

        unit, dist = _safe_unit(pos[dst] - pos[src])

        err = (dist - target).clamp(min=-0.45, max=0.45)

        move = unit * (0.5 * float(self.config.bond_step) * err).unsqueeze(-1)

        delta, weight = _scatter_pair_delta(int(pos.size(0)), torch.stack([src, dst], dim=0), move)

        return pos + delta / weight.clamp_min(1.0).unsqueeze(-1)



    def _nonbonded_repulsion(self, atom: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor, pos: torch.Tensor, priors: FinalChemPriorTables) -> torch.Tensor:

        nonbond = (~_active_bond(edge)) & real_mask[edge_index[0]] & real_mask[edge_index[1]]

        if not bool(nonbond.any()):

            return pos

        ids = torch.nonzero(nonbond, as_tuple=False).flatten()

        src = edge_index[0, ids]

        dst = edge_index[1, ids]

        single = torch.ones_like(src)

        min_dist = 0.62 * self._target_bond_length(torch.stack([atom[src], atom[dst]], dim=0), single, priors).to(device=pos.device, dtype=pos.dtype)

        unit, dist = _safe_unit(pos[dst] - pos[src])

        clash = (min_dist - dist).clamp_min(0.0).clamp_max(0.35)

        active = clash > 0

        if not bool(active.any()):

            return pos

        src = src[active]

        dst = dst[active]

        unit = unit[active]

        clash = clash[active]

        move = -unit * (0.5 * float(self.config.repel_step) * clash).unsqueeze(-1)

        delta, weight = _scatter_pair_delta(int(pos.size(0)), torch.stack([src, dst], dim=0), move)

        return pos + delta / weight.clamp_min(1.0).unsqueeze(-1)



    def _angle13_spring(self, atom: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor, pos: torch.Tensor, priors: FinalChemPriorTables) -> torch.Tensor:

        active_ids = torch.nonzero(_active_bond(edge), as_tuple=False).flatten()

        if int(active_ids.numel()) < 2:

            return pos

        incident: list[list[int]] = [[] for _ in range(int(atom.numel()))]

        for edge_id in active_ids.detach().cpu().tolist():

            a = int(edge_index[0, edge_id].item())

            b = int(edge_index[1, edge_id].item())

            if bool(real_mask[a]) and bool(real_mask[b]):

                incident[a].append(b)

                incident[b].append(a)

        lefts = []

        centers = []

        rights = []

        for center, nbrs in enumerate(incident):

            if len(nbrs) < 2 or len(nbrs) > 5:

                continue

            for i in range(len(nbrs)):

                for j in range(i + 1, len(nbrs)):

                    lefts.append(nbrs[i])

                    centers.append(center)

                    rights.append(nbrs[j])

        if not lefts:

            return pos

        left = torch.tensor(lefts, dtype=torch.long, device=pos.device)

        center = torch.tensor(centers, dtype=torch.long, device=pos.device)

        right = torch.tensor(rights, dtype=torch.long, device=pos.device)

        target = priors.angle13_target[

            atom[left].clamp(0, self.n_atom_types - 1),

            atom[center].clamp(0, self.n_atom_types - 1),

            atom[right].clamp(0, self.n_atom_types - 1),

        ].to(dtype=pos.dtype)

        valid = target > 0

        if not bool(valid.any()):

            return pos

        left = left[valid]

        right = right[valid]

        target = target[valid]

        unit, dist = _safe_unit(pos[right] - pos[left])

        err = (dist - target).clamp(min=-0.5, max=0.5)

        move = unit * (0.5 * float(self.config.angle_step) * err).unsqueeze(-1)

        delta, weight = _scatter_pair_delta(int(pos.size(0)), torch.stack([left, right], dim=0), move)

        return pos + delta / weight.clamp_min(1.0).unsqueeze(-1)



    def _planarity(self, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:

        active = _active_bond(edge)

        

        rigid = active & (edge == 2)

        if not bool(rigid.any()):

            return pos

        delta_total = torch.zeros_like(pos)

        weight = torch.zeros((int(pos.size(0)),), dtype=pos.dtype, device=pos.device)

        for center in torch.nonzero(real_mask, as_tuple=False).flatten().detach().cpu().tolist():

            center = int(center)

            inc = torch.nonzero(active & ((edge_index[0] == center) | (edge_index[1] == center)), as_tuple=False).flatten()

            rigid_inc = torch.nonzero(rigid & ((edge_index[0] == center) | (edge_index[1] == center)), as_tuple=False).flatten()

            if int(inc.numel()) < 2 or int(rigid_inc.numel()) == 0:

                continue

            nbr = torch.where(edge_index[0, inc] == center, edge_index[1, inc], edge_index[0, inc])

            nbr = nbr[real_mask[nbr]]

            if int(nbr.numel()) < 2 or int(nbr.numel()) > 5:

                continue

            pts_idx = torch.cat([torch.tensor([center], dtype=torch.long, device=pos.device), nbr])

            pts = pos[pts_idx]

            centered = pts - pts.mean(dim=0, keepdim=True)

            try:

                _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)

            except Exception:

                continue

            normal = vh[-1]

            signed = centered @ normal

            correction = -signed.unsqueeze(-1) * normal.unsqueeze(0) * float(self.config.plane_step)

            delta_total[pts_idx] += correction

            weight[pts_idx] += 1.0

        return pos + delta_total / weight.clamp_min(1.0).unsqueeze(-1)



    def _kekule_ring_planarity(self, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:

        cycles = _kekule_sp2_cycles(int(pos.size(0)), edge_index, edge, real_mask, max_size=6)

        if not cycles:

            return pos

        delta_total = torch.zeros_like(pos)

        weight = torch.zeros((int(pos.size(0)),), dtype=pos.dtype, device=pos.device)

        step = float(self.config.ring_plane_step)

        if step <= 0.0:

            return pos

        for cycle in cycles:

            if len(cycle) < 5:

                continue

            idx = torch.tensor(list(cycle), dtype=torch.long, device=pos.device)

            pts = pos[idx]

            centered = pts - pts.mean(dim=0, keepdim=True)

            try:

                _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)

            except Exception:

                continue

            normal = vh[-1]

            signed = centered @ normal

            correction = -signed.unsqueeze(-1) * normal.unsqueeze(0) * step

            delta_total[idx] += correction

            weight[idx] += 1.0

        return pos + delta_total / weight.clamp_min(1.0).unsqueeze(-1)



    def _removal_keeps_components(

        self,

        node_idx: int,

        edge: torch.Tensor,

        edge_index: torch.Tensor,

        real_mask: torch.Tensor,

    ) -> bool:

        if not bool(real_mask[node_idx]):

            return False

        remaining = real_mask.clone()

        remaining[node_idx] = False

        if int(remaining.sum().item()) < 2:

            return False

        before = _components(int(real_mask.numel()), edge_index, edge, real_mask)

        after = _components(int(real_mask.numel()), edge_index, edge, remaining)

        return len(after) <= len(before)



    def _severe_close_fake_repair(

        self,

        atom: torch.Tensor,

        edge: torch.Tensor,

        edge_index: torch.Tensor,

        real_mask: torch.Tensor,

        pos: torch.Tensor,

        priors: FinalChemPriorTables,

    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        fake_idx = int(self.n_atom_types - 1)

        if not self.fake_atoms or fake_idx < 0:

            return atom, edge, real_mask

        out_atom = atom.clone()

        out_edge = edge.clone()

        out_real = real_mask.clone()

        src, dst = edge_index

        pair_mask = out_real[src] & out_real[dst]

        if not bool(pair_mask.any()):

            return out_atom, out_edge, out_real

        ids = torch.nonzero(pair_mask, as_tuple=False).flatten()

        pair_atom = torch.stack([out_atom[src[ids]], out_atom[dst[ids]]], dim=0)

        bond_type = out_edge[ids].clamp(0, min(4, self.n_bond_types - 1))

        single = torch.ones_like(bond_type)

        lower_bond = self._target_bond_lower(pair_atom, bond_type, priors).to(device=pos.device, dtype=pos.dtype)

        lower_single = self._target_bond_lower(pair_atom, single, priors).to(device=pos.device, dtype=pos.dtype)

        target = torch.where(_active_bond(out_edge[ids]), lower_bond, lower_single)

        valid = target > 0

        if not bool(valid.any()):

            return out_atom, out_edge, out_real

        ids = ids[valid]

        target = target[valid]

        dist = torch.linalg.norm(pos[dst[ids]] - pos[src[ids]], dim=-1)

        ratio = dist / target.clamp_min(1e-6)

        severe = ratio < float(self.config.severe_close_ratio)

        if not bool(severe.any()):

            return out_atom, out_edge, out_real



        ids = ids[severe]

        ratio = ratio[severe]

        order = torch.argsort(ratio)

        max_fake = int(self.config.severe_close_max_fake_atoms)

        n_faked = 0

        for edge_id in ids[order].detach().cpu().tolist():

            if max_fake >= 0 and n_faked >= max_fake:

                break

            a = int(src[edge_id].item())

            b = int(dst[edge_id].item())

            if not bool(out_real[a]) or not bool(out_real[b]):

                continue

            active = _active_bond(out_edge)

            deg = torch.zeros((int(out_atom.numel()),), dtype=torch.long, device=out_atom.device)

            active_ids = torch.nonzero(active & out_real[src] & out_real[dst], as_tuple=False).flatten()

            if int(active_ids.numel()) > 0:

                ones = torch.ones((int(active_ids.numel()),), dtype=torch.long, device=out_atom.device)

                deg.index_add_(0, src[active_ids], ones)

                deg.index_add_(0, dst[active_ids], ones)



            candidates: list[int] = []

            for node in (a, b):

                if int(deg[node].item()) == 1 and self._removal_keeps_components(node, out_edge, edge_index, out_real):

                    candidates.append(node)

            if not candidates:

                for node in (a, b):

                    if self._removal_keeps_components(node, out_edge, edge_index, out_real):

                        candidates.append(node)

            if not candidates:

                continue



            if len(candidates) == 1:

                chosen = candidates[0]

            else:

                val = self._valence(int(out_atom.numel()), edge_index, out_edge)

                caps = self.max_valence.to(device=out_atom.device, dtype=torch.float32)[out_atom.clamp(0, self.n_atom_types - 1)]

                

                chosen = sorted(

                    candidates,

                    key=lambda node: (

                        int(deg[node].item()),

                        -float((val[node] - caps[node]).item()),

                    ),

                )[0]



            out_atom[chosen] = fake_idx

            out_real[chosen] = False

            incident = (src == chosen) | (dst == chosen)

            out_edge[incident] = 0

            n_faked += 1

        return out_atom, out_edge, out_real



    def _reconnect_fragments(self, atom: torch.Tensor, edge: torch.Tensor, edge_index: torch.Tensor, real_mask: torch.Tensor, pos: torch.Tensor, priors: FinalChemPriorTables) -> tuple[torch.Tensor, torch.Tensor]:

        out_edge = edge.clone()

        out_pos = pos.clone()

        for _ in range(max(0, int(self.config.fragment_max_add_edges))):

            comps = _components(int(atom.numel()), edge_index, out_edge, real_mask)

            if len(comps) <= 1:

                break

            comp_id = torch.full((int(atom.numel()),), -1, dtype=torch.long, device=pos.device)

            for idx, comp in enumerate(comps):

                comp_id[torch.tensor(comp, dtype=torch.long, device=pos.device)] = idx

            src, dst = edge_index

            cross = (~_active_bond(out_edge)) & (comp_id[src] >= 0) & (comp_id[dst] >= 0) & (comp_id[src] != comp_id[dst])

            if not bool(cross.any()):

                break

            ids = torch.nonzero(cross, as_tuple=False).flatten()

            single = torch.ones_like(ids)

            left = atom[src[ids]].clamp(0, self.n_atom_types - 1)

            right = atom[dst[ids]].clamp(0, self.n_atom_types - 1)

            target = priors.bond_target[left, right, single].to(device=pos.device, dtype=pos.dtype)

            lower = priors.bond_lower[left, right, single].to(device=pos.device, dtype=pos.dtype)

            upper = priors.bond_upper[left, right, single].to(device=pos.device, dtype=pos.dtype)

            has_prior = priors.bond_has_prior[left, right, single]

            dist = torch.linalg.norm(out_pos[dst[ids]] - out_pos[src[ids]], dim=-1)

            in_window = has_prior & (dist >= lower * 0.92) & (dist <= upper * 1.08)

            if bool(in_window.any()):

                score = -torch.abs(dist - target)

                score = torch.where(in_window, score, torch.full_like(score, -1e9))

            else:

                

                

                fallback = has_prior & (dist <= target * 2.8 + 1.0)

                if not bool(fallback.any()):

                    fallback = dist <= target * 2.0 + 0.6

                score = -torch.abs(dist - target)

                score = torch.where(fallback, score, torch.full_like(score, -1e9))

            if float(score.max().item()) <= -1e8:

                break

            edge_id = ids[int(torch.argmax(score).item())]

            a = int(src[edge_id].item())

            b = int(dst[edge_id].item())

            ca = int(comp_id[a].item())

            cb = int(comp_id[b].item())

            comp_a = torch.tensor(comps[ca], dtype=torch.long, device=pos.device)

            comp_b = torch.tensor(comps[cb], dtype=torch.long, device=pos.device)

            unit, d = _safe_unit((out_pos[b] - out_pos[a]).view(1, 3))

            targ = priors.bond_target[

                atom[a].clamp(0, self.n_atom_types - 1),

                atom[b].clamp(0, self.n_atom_types - 1),

                torch.tensor(1, dtype=torch.long, device=pos.device),

            ].to(dtype=pos.dtype)

            shift = unit[0] * ((d[0] - targ).clamp_min(0.0) * 0.5 * float(self.config.fragment_move_step))

            if float(shift.norm().item()) > 0.0:

                if int(comp_a.numel()) <= int(comp_b.numel()):

                    out_pos[comp_a] = out_pos[comp_a] + shift

                else:

                    out_pos[comp_b] = out_pos[comp_b] - shift

            out_edge[edge_id] = 1

        return out_edge, out_pos
