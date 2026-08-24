from __future__ import annotations



import itertools



import torch





def _permutation_parity(perm: tuple[int, int, int]) -> int:

    inversions = 0

    for i in range(len(perm)):

        for j in range(i + 1, len(perm)):

            if perm[i] > perm[j]:

                inversions += 1

    return -1 if inversions % 2 else 1





def _build_cube_rotations() -> tuple[torch.Tensor, list[tuple[int, int, int]], list[tuple[int, ...]]]:

    matrices: list[torch.Tensor] = []

    permutations: list[tuple[int, int, int]] = []

    flips: list[tuple[int, ...]] = []



    for perm in itertools.permutations(range(3)):

        perm_parity = _permutation_parity(perm)

        for signs in itertools.product((-1, 1), repeat=3):

            if perm_parity * signs[0] * signs[1] * signs[2] != 1:

                continue



            matrix = torch.zeros((3, 3), dtype=torch.float32)

            for row_idx, col_idx in enumerate(perm):

                matrix[row_idx, col_idx] = float(signs[row_idx])



            matrices.append(matrix)

            permutations.append(tuple(int(x) for x in perm))

            flips.append(tuple(idx for idx, sign in enumerate(signs) if sign < 0))



    if len(matrices) != 24:

        raise RuntimeError(f"Expected 24 proper cube rotations, got {len(matrices)}")



    return torch.stack(matrices, dim=0), permutations, flips





CUBE_ROTATION_MATRICES, CUBE_ROTATION_PERMUTATIONS, CUBE_ROTATION_FLIPS = _build_cube_rotations()

N_CUBE_ROTATIONS = int(CUBE_ROTATION_MATRICES.shape[0])





def get_cube_rotation_matrix(rotation_idx: int, *, device=None, dtype=None) -> torch.Tensor:

    rotation = CUBE_ROTATION_MATRICES[int(rotation_idx)]

    if device is not None or dtype is not None:

        rotation = rotation.to(device=device if device is not None else rotation.device, dtype=dtype or rotation.dtype)

    return rotation





def apply_cube_rotation_to_positions(positions: torch.Tensor, rotation_idx: int) -> torch.Tensor:

    rotation = get_cube_rotation_matrix(rotation_idx, device=positions.device, dtype=positions.dtype)

    return positions @ rotation.T





def apply_cube_rotation_to_grid(grid: torch.Tensor, rotation_idx: int) -> torch.Tensor:

    if grid.ndim not in (3, 4):

        raise ValueError(f"Expected 3D grid or 4D channel-first grid, got shape {tuple(grid.shape)}")



    perm = CUBE_ROTATION_PERMUTATIONS[int(rotation_idx)]

    flips = CUBE_ROTATION_FLIPS[int(rotation_idx)]



    if grid.ndim == 3:

        rotated = grid.permute(perm)

        if flips:

            rotated = torch.flip(rotated, dims=flips)

        return rotated



    rotated = grid.permute((0, perm[0] + 1, perm[1] + 1, perm[2] + 1))

    if flips:

        rotated = torch.flip(rotated, dims=tuple(axis + 1 for axis in flips))

    return rotated

