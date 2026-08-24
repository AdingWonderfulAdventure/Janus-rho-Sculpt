import pytorch_lightning as pl

from torch.utils.data import DataLoader

import torch

import dgl



from stage3.data_processing.dataset import MoleculeDataset, collate

from stage3.data_processing.adaptive_sampler import AdaptiveEdgeSampler



class MoleculeDataModule(pl.LightningDataModule):



    def __init__(

        self,

        dataset_config: dict,

        dm_prior_config: dict,

        batch_size: int,

        num_workers: int = 0,

        train_num_workers: int | None = None,

        val_num_workers: int | None = None,

        prefetch_factor: int | None = None,

        pin_memory: bool = False,

        distributed: bool = False,

        max_num_edges: int = None,

    ):

        super().__init__()

        self.distributed = distributed

        self.dataset_config = dataset_config

        self.batch_size = batch_size

        self.num_workers = num_workers

        self.train_num_workers = num_workers if train_num_workers is None else int(train_num_workers)

        self.val_num_workers = self.train_num_workers if val_num_workers is None else int(val_num_workers)

        self.prefetch_factor = None if prefetch_factor is None else int(prefetch_factor)

        self.pin_memory = bool(pin_memory)

        self.prior_config = dm_prior_config

        self.max_num_edges = max_num_edges

        self.save_hyperparameters()



    def setup(self, stage: str):



        if stage == 'fit':

            self.train_dataset = self.load_dataset('train')

            self.val_dataset = self.load_dataset('val')



    def load_dataset(self, dataset_name: str):

        return MoleculeDataset(dataset_name, self.dataset_config, prior_config=self.prior_config)



    def train_dataloader(self):



        if self.max_num_edges is not None:

            batch_sampler = AdaptiveEdgeSampler(self.train_dataset, self.max_num_edges, distributed=self.distributed)

            batch_kwargs = {

                'batch_sampler':batch_sampler,

            }

        else:

            batch_kwargs = {

                'batch_size': self.batch_size,

                'shuffle': True,

            }

        loader_kwargs = {

            'collate_fn': collate,

            'num_workers': self.train_num_workers,

            'pin_memory': self.pin_memory,

        }

        if self.train_num_workers > 0:

            loader_kwargs['persistent_workers'] = True

            if self.prefetch_factor is not None:

                loader_kwargs['prefetch_factor'] = self.prefetch_factor



        dataloader = DataLoader(self.train_dataset, 

                                **loader_kwargs,

                                **batch_kwargs)



        return dataloader

    

    def val_dataloader(self):



        if self.max_num_edges is not None:

            batch_sampler = AdaptiveEdgeSampler(self.val_dataset, self.max_num_edges, distributed=self.distributed)

            batch_kwargs = {

                'batch_sampler': batch_sampler,

            }

        else:

            batch_kwargs = {

                'batch_size': self.batch_size * 2,

                'shuffle': True,

            }

        loader_kwargs = {

            'collate_fn': collate,

            'num_workers': self.val_num_workers,

            'pin_memory': self.pin_memory,

        }

        if self.val_num_workers > 0:

            loader_kwargs['persistent_workers'] = True

            if self.prefetch_factor is not None:

                loader_kwargs['prefetch_factor'] = self.prefetch_factor



        dataloader = DataLoader(self.val_dataset, 

                                **loader_kwargs,

                                **batch_kwargs)



        return dataloader

