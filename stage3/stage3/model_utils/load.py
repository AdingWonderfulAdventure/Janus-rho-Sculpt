from stage3.models.stage3 import Stage3

from pathlib import Path

import yaml

from stage3.data_processing.data_module import MoleculeDataModule

from copy import deepcopy

import torch



def read_config_file(config_file: Path) -> dict:

    

    with open(config_file, 'r') as f:

        config = yaml.load(f, Loader=yaml.FullLoader)

    return config



def model_from_config(config: dict, seed_ckpt: Path = None) -> Stage3:

    finetune_mode = str(config.get('finetune', {}).get('mode', '') or '')

    if finetune_mode == 'protein_clearance':

        raise ValueError('protein_clearance finetuning is not included in the minimal Stage3 upload scaffold.')



    atom_type_map = config['dataset']['atom_map']

    charge_values = config['dataset'].get('charge_values')

    vector_field_config = deepcopy(config['vector_field'])

    vector_field_config.setdefault('use_ed_frame', bool(config['dataset'].get('use_ed_frame', False)))

    mol_fm_config = deepcopy(config['mol_fm'])

    if charge_values is not None:

        mol_fm_config.setdefault('charge_values', charge_values)

    

    processed_data_dir = Path(config['dataset']['processed_data_dir'])



    if seed_ckpt is not None:

        model = Stage3(atom_type_map=atom_type_map, 

                        processed_data_dir=processed_data_dir,

                        vector_field_config=vector_field_config,

                        interpolant_scheduler_config=config['interpolant_scheduler'], 

                        lr_scheduler_config=config['lr_scheduler'],

                        **mol_fm_config)

        checkpoint = torch.load(seed_ckpt, map_location='cpu', weights_only=False)

        state_dict = checkpoint.get('state_dict', checkpoint)

        model_state = model.state_dict()

        compatible_state = {

            key: value

            for key, value in state_dict.items()

            if key in model_state and tuple(model_state[key].shape) == tuple(value.shape)

        }

        incompatible_keys = sorted(set(state_dict.keys()) - set(compatible_state.keys()))

        missing_keys = sorted(set(model_state.keys()) - set(compatible_state.keys()))

        load_result = model.load_state_dict(compatible_state, strict=False)

        setattr(model, '_seed_ckpt_missing_keys', list(load_result.missing_keys))

        setattr(model, '_seed_ckpt_unexpected_keys', list(load_result.unexpected_keys))

        setattr(model, '_seed_ckpt_incompatible_keys', incompatible_keys)

        setattr(model, '_seed_ckpt_filtered_missing_keys', missing_keys)

    else:

        model = Stage3(atom_type_map=atom_type_map, 

                        processed_data_dir=processed_data_dir,

                        vector_field_config=vector_field_config,

                        interpolant_scheduler_config=config['interpolant_scheduler'], 

                        lr_scheduler_config=config['lr_scheduler'],

                        **mol_fm_config)

    

    return model



def data_module_from_config(config: dict) -> MoleculeDataModule:

    batch_size = config['training']['batch_size']

    num_workers = config['training']['num_workers']

    train_num_workers = config['training'].get('train_num_workers')

    val_num_workers = config['training'].get('val_num_workers')

    prefetch_factor = config['training'].get('prefetch_factor')

    pin_memory = config['training'].get('pin_memory', False)



    try:

        max_num_edges = config['training']['max_num_edges']

    except KeyError:

        max_num_edges = None



    try:

        fake_atom_p = config['mol_fm']['fake_atom_p']

    except KeyError:

        fake_atom_p = 0.0



    try:

        fake_atom_std = config['mol_fm']['fake_atom_std']

    except KeyError:

        fake_atom_std = 1.0

    fake_atom_boundary_frac = float(config['mol_fm'].get('fake_atom_boundary_frac', 0.3))

    fake_atom_boundary_dist = float(config['mol_fm'].get('fake_atom_boundary_dist', 1.4))

    fake_atom_boundary_noise = float(config['mol_fm'].get('fake_atom_boundary_noise', 0.2))

    fake_atom_support_threshold = float(config['mol_fm'].get('fake_atom_support_threshold', 0.8))



    

    if config['training']['trainer_args']['devices'] > 1:

        distributed = True

    else:

        distributed = False



    dataset_config = config['dataset']

    dataset_config = deepcopy(dataset_config)

    dataset_config['fake_atom_p'] = fake_atom_p

    dataset_config['fake_atom_std'] = fake_atom_std

    dataset_config['fake_atom_boundary_frac'] = fake_atom_boundary_frac

    dataset_config['fake_atom_boundary_dist'] = fake_atom_boundary_dist

    dataset_config['fake_atom_boundary_noise'] = fake_atom_boundary_noise

    dataset_config['fake_atom_support_threshold'] = fake_atom_support_threshold

    dataset_config['explicit_aromaticity'] = config['mol_fm'].get('explicit_aromaticity', False)



    data_module = MoleculeDataModule(dataset_config=dataset_config,

                                     dm_prior_config=config['mol_fm']['prior_config'],

                                     max_num_edges=max_num_edges,

                                     batch_size=batch_size, 

                                     num_workers=num_workers,

                                     train_num_workers=train_num_workers,

                                     val_num_workers=val_num_workers,

                                     prefetch_factor=prefetch_factor,

                                     pin_memory=pin_memory,

                                     distributed=distributed)

    

    return data_module
