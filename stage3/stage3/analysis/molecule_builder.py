import torch

from rdkit import Chem, RDLogger

from rdkit.Geometry import Point3D

import dgl

from typing import List, Dict, Sequence

from stage3.data_processing.priors import rigid_alignment

from stage3.data_processing.utils import get_upper_edge_mask

from torch.nn.functional import one_hot



bond_type_map = [None, Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE, Chem.rdchem.BondType.TRIPLE,

             Chem.rdchem.BondType.AROMATIC, None] 



bond_type_to_idx = { bond_type:idx for idx, bond_type in enumerate(bond_type_map)}

bond_type_to_idx[None] = 0



DEFAULT_CHARGE_VALUES = (-2, -1, 0, 1, 2, 3)





def normalize_charge_values(charge_values: Sequence[int] | None) -> tuple[int, ...]:

    if charge_values is None:

        return DEFAULT_CHARGE_VALUES

    out = tuple(int(value) for value in charge_values)

    if len(out) == 0:

        raise ValueError("charge_values must not be empty.")

    if len(set(out)) != len(out):

        raise ValueError(f"charge_values contains duplicates: {out}")

    return out





class SampledMolecule:



    def __init__(self, g: dgl.DGLGraph, 

        atom_type_map: List[str], 

        traj_frames: Dict[str, torch.Tensor] = None,

        ctmc_mol: bool = True, 

        fake_atoms: bool = False, 

        exclude_charges: bool = False, 

        align_traj: bool = True,

        build_xt_traj=True,

        build_ep_traj=True,

        explicit_aromaticity: bool = False,

        charge_values: Sequence[int] | None = None,

    ):

        



        atom_type_map = list(atom_type_map) 



        self.exclude_charges = exclude_charges

        self.align_traj = align_traj

        self.ctmc_mol = ctmc_mol

        self.fake_atoms = fake_atoms

        self.explicit_aromaticity = explicit_aromaticity

        self.charge_values = normalize_charge_values(charge_values)



        if fake_atoms:

            atom_type_map.append('Sn') 



        if ctmc_mol:

            atom_type_map.append('Se') 

        

        

        self.g = g



        self.positions, self.atom_types, self.atom_charges, self.bond_types, self.bond_src_idxs, self.bond_dst_idxs = extract_moldata_from_graph(

            copy_graph(g), 

            atom_type_map, 

            exclude_charges=exclude_charges,

            ctmc_mol=self.ctmc_mol,

            fake_atoms=self.fake_atoms,

            show_fake_atoms=False,

            explicit_aromaticity=self.explicit_aromaticity,

            charge_values=self.charge_values,

            )



        self.atom_type_map = atom_type_map

        self.num_atom_types = len(atom_type_map)



        self.num_atoms = g.num_nodes()

        if self.fake_atoms:

            fake_atom_token_idx  = len(atom_type_map) - 2 

            fake_atom_mask = g.ndata['a_1'].argmax(dim=1) == fake_atom_token_idx

            n_fake_atoms = fake_atom_mask.sum().item()

            self.num_atoms -= n_fake_atoms



        

        self.rdkit_mol = self.build_molecule()



        

        self.valencies = self.compute_valencies(arom_dependent=explicit_aromaticity)



        

        self.traj_frames = traj_frames

        if traj_frames is not None:



            if build_xt_traj:

                self.traj_mols = self.process_traj_frames(traj_frames) 



            

            if 'x_1_pred' in traj_frames and build_ep_traj:

                self.ep_traj_mols = self.process_traj_frames(traj_frames, ep_traj=True)



    @classmethod

    def from_rdkit_mol(cls, mol: Chem.Mol, atom_type_map: List[str] = None, **kwargs):

        



        if atom_type_map is None:

            atom_types = [ atom.GetSymbol() for atom in mol.GetAtoms() ]

            atom_type_map = list(set(atom_types))



        atom_type_to_idx = {atom_type: i for i, atom_type in enumerate(atom_type_map)}



        

        positions = mol.GetConformer().GetPositions()

        positions = torch.from_numpy(positions)



        

        

        atom_types_idx = torch.zeros(mol.GetNumAtoms()).long()

        atom_charges = torch.zeros_like(atom_types_idx)

        for i, atom in enumerate(mol.GetAtoms()):

            atom_types_idx[i] = atom_type_to_idx[atom.GetSymbol()]

            atom_charges[i] = atom.GetFormalCharge()

        charge_values = normalize_charge_values(kwargs.get('charge_values'))

        charge_value_to_idx = {int(value): idx for idx, value in enumerate(charge_values)}

        charge_idxs = torch.empty_like(atom_charges)

        for i, charge in enumerate(atom_charges.tolist()):

            if int(charge) not in charge_value_to_idx:

                raise ValueError(f"Atom formal charge {int(charge)} not present in charge_values={list(charge_values)}")

            charge_idxs[i] = charge_value_to_idx[int(charge)]



        

        adj = torch.from_numpy(Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True))

        edge_index = adj.triu().nonzero().contiguous() 



        bond_types = adj[edge_index[:, 0], edge_index[:, 1]]

        bond_src_idxs = edge_index[:, 0]

        bond_dst_idxs = edge_index[:, 1]

        bond_types[bond_types == 1.5] = 4

        edge_attr = bond_types.type(torch.int32)



        

        g = dgl.graph((bond_src_idxs, bond_dst_idxs), num_nodes=mol.GetNumAtoms())



        

        g.ndata['x_1'] = positions

        g.ndata['a_1'] = one_hot(atom_types_idx.long(), num_classes=len(atom_type_map)).float()

        g.ndata['c_1'] = one_hot(charge_idxs.long(), num_classes=len(charge_values)).float()

        g.edata['e_1'] = one_hot(edge_attr.long(), num_classes=5).float()

        g.edata['ue_mask'] = torch.ones(g.num_edges()).bool()



        return cls(g, atom_type_map=atom_type_map, **kwargs)

    

    

    def build_molecule(self):

        mol = build_molecule(self.positions, self.atom_types, self.atom_charges, self.bond_src_idxs, self.bond_dst_idxs, self.bond_types)

        return mol

    

    def compute_valencies(self, arom_dependent: bool = False):

        



        adj = torch.zeros((self.num_atoms, self.num_atoms)).float()

        adjusted_bond_types = self.bond_types.clone().float().float()

        adjusted_bond_types[adjusted_bond_types == 4] = 1.5

        adjusted_bond_types = adjusted_bond_types.float()

        adj[self.bond_src_idxs, self.bond_dst_idxs] = adjusted_bond_types

        adj[self.bond_dst_idxs, self.bond_src_idxs] = adjusted_bond_types





        valencies = torch.sum(adj, dim=-1)



        if arom_dependent:

            n_arom = (adj == 1.5).sum(dim=-1)

            non_arom_valence = (valencies - n_arom*1.5).long()

            valencies = torch.stack([n_arom, non_arom_valence], dim=1)



        

        return valencies

    

    def process_traj_frames(self, traj_frames: Dict[str, torch.Tensor], ep_traj: bool = False):

        

        

        g_dummy = copy_graph(self.g)



        if ep_traj:

            n_frames = traj_frames['x_1_pred'].shape[0]

            x_final = traj_frames['x_1_pred'][-1]

        else:

            n_frames = traj_frames['x'].shape[0]

            x_final = traj_frames['x'][-1] 



        traj_mols = []

        for frame_idx in range(n_frames):



            

            for feat in traj_frames.keys():



                if '1_pred' in feat:

                    continue



                if feat == 'e':

                    data_src = g_dummy.edata

                else:

                    data_src = g_dummy.ndata



                if ep_traj:

                    traj_key = f'{feat}_1_pred'

                else:

                    traj_key = feat



                data_src[f'{feat}_1'] = traj_frames[traj_key][frame_idx].clone()



            

            positions, atom_types, atom_charges, bond_types, bond_src_idxs, bond_dst_idxs = extract_moldata_from_graph(

                g_dummy, 

                self.atom_type_map,

                ctmc_mol=self.ctmc_mol,

                fake_atoms=self.fake_atoms,

                show_fake_atoms=True, 

                explicit_aromaticity=self.explicit_aromaticity,

                charge_values=self.charge_values,

                )



            

            if self.align_traj:

                positions = rigid_alignment(positions, x_final)



            

            mol = build_molecule(positions, atom_types, atom_charges, bond_src_idxs, bond_dst_idxs, bond_types)



            

            traj_mols.append(mol)



        traj_mols = [mol for mol in traj_mols if mol is not None]



        if len(traj_mols) < len(traj_frames):

            print(f'WARNING: {len(traj_frames) - len(traj_mols)} frames were not converted to rdkit molecules')



        return traj_mols

    



def extract_moldata_from_graph(g: dgl.DGLGraph, 

                               atom_type_map: List[str], 

                               exclude_charges: bool = False, 

                               ctmc_mol: bool = False, 

                               fake_atoms: bool = False, 

                               show_fake_atoms: bool = False,

                               explicit_aromaticity: bool = False,

                               charge_values: Sequence[int] | None = None,

                               ):



    charge_values = normalize_charge_values(charge_values)

    charge_value_tensor = torch.tensor(charge_values, dtype=torch.long, device=g.device)

    

    if ctmc_mol and 'c_1' in g.ndata and int(g.ndata['c_1'].shape[-1]) == int(charge_value_tensor.numel()) + 1:

        charge_value_tensor = torch.cat(

            [charge_value_tensor, torch.zeros((1,), dtype=charge_value_tensor.dtype, device=charge_value_tensor.device)],

            dim=0,

        )



    

    if fake_atoms and not show_fake_atoms:

        fake_atom_token_idx  = len(atom_type_map) - 2 

        fake_atom_mask = g.ndata['a_1'].argmax(dim=1) == fake_atom_token_idx

        fake_atom_idxs = torch.where(fake_atom_mask)[0]

        g.remove_nodes(fake_atom_idxs)



    

    positions = g.ndata['x_1']



    

    positions = g.ndata['x_1']

    atom_types = g.ndata['a_1'].argmax(dim=1)

    atom_types = [atom_type_map[int(atom)] for atom in atom_types]



    if exclude_charges:

        atom_charges = None

    else:

        atom_charge_idxs = g.ndata['c_1'].argmax(dim=1)

        if int(atom_charge_idxs.max().item()) >= int(charge_value_tensor.numel()):

            raise IndexError(

                f"Charge index {int(atom_charge_idxs.max().item())} out of bounds for charge_values={list(charge_values)}"

            )

        atom_charges = charge_value_tensor[atom_charge_idxs].cpu()



    

    bond_types = g.edata['e_1'].argmax(dim=1)

    

    mask_idx = 5 if explicit_aromaticity else 4

    bond_types[bond_types == mask_idx] = 0 

    bond_src_idxs, bond_dst_idxs = g.edges()



    

    upper_edge_mask = g.edata['ue_mask']

    bond_types = bond_types[upper_edge_mask]

    bond_src_idxs = bond_src_idxs[upper_edge_mask]

    bond_dst_idxs = bond_dst_idxs[upper_edge_mask]



    

    bond_mask = bond_types != 0

    bond_types = bond_types[bond_mask]

    bond_src_idxs = bond_src_idxs[bond_mask]

    bond_dst_idxs = bond_dst_idxs[bond_mask]



    return positions, atom_types, atom_charges, bond_types, bond_src_idxs, bond_dst_idxs





def build_molecule(positions, atom_types, atom_charges, bond_src_idxs, bond_dst_idxs, bond_types):

    

    

    mol = Chem.RWMol()

    for atom_type, charge in zip(atom_types, atom_charges):

        a = Chem.Atom(atom_type)

        if charge != 0:

            a.SetFormalCharge(int(charge))

        mol.AddAtom(a)



    

    for bond_type, src_idx, dst_idx in zip(bond_types, bond_src_idxs, bond_dst_idxs):

        src_idx = int(src_idx)

        dst_idx = int(dst_idx)

        mol.AddBond(src_idx, dst_idx, bond_type_map[bond_type])



    try:

        mol = mol.GetMol()

    except Chem.KekulizeException:

        return None



    

    conf = Chem.Conformer(mol.GetNumAtoms())

    for i in range(mol.GetNumAtoms()):

        x, y, z = positions[i]

        x, y, z = float(x), float(y), float(z)

        conf.SetAtomPosition(i, Point3D(x,y,z))

    mol.AddConformer(conf)



    return mol





def copy_graph(g: dgl.DGLGraph) -> dgl.DGLGraph:

    

    

    edges = g.edges(form='uv')



    

    num_nodes = g.num_nodes()



    g_copy = dgl.graph(edges, num_nodes=num_nodes, device=g.device)



    

    for nfeat in g.ndata.keys():

        g_copy.ndata[nfeat] = g.ndata[nfeat].detach().clone()



    

    for efeat in g.edata.keys():

        g_copy.edata[efeat] = g.edata[efeat].detach().clone()





    return g_copy



def dataset_mol_to_sampled_mol(g, atom_type_map, state='1_true', **kwargs) -> SampledMolecule:

    for feat in 'xace':

        if feat == 'e':

            data_src = g.edata

        else:

            data_src = g.ndata

        data_src[f'{feat}_1'] = data_src[f'{feat}_{state}']



    g.edata['ue_mask'] = get_upper_edge_mask(g)

    return SampledMolecule(g, atom_type_map, **kwargs)



def dataset_mol_to_rdmol(g, atom_type_map, **kwargs):

    return dataset_mol_to_sampled_mol(g, atom_type_map, **kwargs).rdkit_mol

