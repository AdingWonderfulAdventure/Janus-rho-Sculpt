import torch

import torch.nn as nn

import torch.nn.functional as F

from torch.utils.checkpoint import checkpoint



from jrs_core.models.stage2.pocket_encoder import PocketEncoder

from jrs_core.models.stage2.aux_losses import aux_loss_weighted_l1

from .diffusion_dit_zero import DiffusionDiTZero

from .gaussian_diffusion import GaussianDiffusion





class Stage2DiffusionMuDiTZeroModel(nn.Module):

    



    def __init__(

        self,

        vae_decoder=None,

        stage1_latent_modulator=None,

        latent_channels=32,

        pocket_in_channels=5,

        pocket_feat_channels=192,

        dim=768,

        depth=12,

        heads=12,

        timesteps=1000,

        beta_start=0.0001,

        beta_end=0.02,

        time_emb_dim=128,

        pocket_emb_dim=512,

        cond_emb_dim=256,

        cross_attn_layers=4,

        use_global_pocket_adaln=True,

        use_relative_distance_bias=True,

        rel_pos_num_rbf=32,

        rel_pos_max_dist=9.0,

        lambda_diff=10.0,

        lambda_decode=1.0,

        cond_drop_prob=0.1,

        use_decode_checkpoint=True,

        decode_fg_weight=25.0,

        decode_fg_threshold=0.05,

        decode_t_threshold=0.25,

        latent_mean=None,

        latent_std=None,

    ):

        super().__init__()

        self.pocket_encoder = PocketEncoder(

            in_channels=pocket_in_channels,

            feat_channels=pocket_feat_channels,

        )

        self.diffusion_dit = DiffusionDiTZero(

            latent_channels=latent_channels,

            pocket_channels=pocket_feat_channels,

            dim=dim,

            depth=depth,

            heads=heads,

            timesteps=timesteps,

            time_emb_dim=time_emb_dim,

            pocket_emb_dim=pocket_emb_dim,

            cond_emb_dim=cond_emb_dim,

            cross_attn_layers=cross_attn_layers,

            use_global_pocket_adaln=use_global_pocket_adaln,

            use_relative_distance_bias=use_relative_distance_bias,

            rel_pos_num_rbf=rel_pos_num_rbf,

            rel_pos_max_dist=rel_pos_max_dist,

        )

        self.diffusion = GaussianDiffusion(

            timesteps=timesteps,

            beta_start=beta_start,

            beta_end=beta_end,

        )



        self.vae_decoder = vae_decoder

        if vae_decoder is not None:

            for param in vae_decoder.parameters():

                param.requires_grad = False

        self.stage1_latent_modulator = stage1_latent_modulator

        if stage1_latent_modulator is not None:

            for param in stage1_latent_modulator.parameters():

                param.requires_grad = False



        self.latent_channels = latent_channels

        self.timesteps = timesteps

        self.lambda_diff = lambda_diff

        self.lambda_decode = lambda_decode

        self.cond_drop_prob = cond_drop_prob

        self.use_decode_checkpoint = use_decode_checkpoint

        self.decode_fg_weight = decode_fg_weight

        self.decode_fg_threshold = decode_fg_threshold

        self.decode_t_threshold = decode_t_threshold



        if latent_mean is None:

            latent_mean = torch.zeros(1, latent_channels, 1, 1, 1)

        if latent_std is None:

            latent_std = torch.ones(1, latent_channels, 1, 1, 1)

        latent_mean = latent_mean.detach().float().view(1, latent_channels, 1, 1, 1)

        latent_std = torch.clamp(

            latent_std.detach().float().view(1, latent_channels, 1, 1, 1),

            min=1e-6,

        )

        self.register_buffer('latent_mean', latent_mean)

        self.register_buffer('latent_std', latent_std)



    def _normalize_z_final(self, z_final):

        return (z_final - self.latent_mean) / self.latent_std



    def _denormalize_z_final(self, z_final_norm):

        return z_final_norm * self.latent_std + self.latent_mean



    def forward(self, pocket_ed, z_final_gt=None, ligand_ed_gt=None):

        device = pocket_ed.device

        losses = {

            'loss_aux': torch.tensor(0.0, device=device),

            'loss_diff': torch.tensor(0.0, device=device),

            'loss_decode': torch.tensor(0.0, device=device),

        }



        pocket_feat = self.pocket_encoder(pocket_ed)

        if z_final_gt is not None:

            z_final_gt_norm = self._normalize_z_final(z_final_gt)

            bsz = z_final_gt_norm.shape[0]

            t = torch.randint(0, self.timesteps, (bsz,), device=device)

            noise = torch.randn_like(z_final_gt_norm)

            x_t = self.diffusion.q_sample(z_final_gt_norm, t, noise)



            pocket_feat_input = pocket_feat

            if self.training and self.cond_drop_prob > 0:

                keep_mask = (

                    torch.rand(bsz, device=device, dtype=pocket_feat.dtype)

                    >= self.cond_drop_prob

                ).view(-1, 1, 1, 1, 1)

                pocket_feat_input = pocket_feat * keep_mask



            x0_pred_norm = self.diffusion_dit(x_t, t, pocket_feat_input)

            losses['loss_diff'] = self.diffusion.training_losses(

                x0_pred_norm,

                z_final_gt_norm,

                x_t,

                t,

            )



            if ligand_ed_gt is not None and self.vae_decoder is not None and self.lambda_decode > 0:

                cutoff = int(round(float(self.decode_t_threshold) * float(self.timesteps)))

                low_t_mask = t < max(cutoff, 1)

                if low_t_mask.any():

                    x0_pred = self._denormalize_z_final(x0_pred_norm[low_t_mask])

                    ligand_ed_pred = self._decode_z_final(x0_pred)

                    losses['loss_decode'] = aux_loss_weighted_l1(

                        ligand_ed_pred,

                        ligand_ed_gt[low_t_mask],

                        fg_weight=self.decode_fg_weight,

                        threshold=self.decode_fg_threshold,

                    )



        losses['loss'] = (

            self.lambda_diff * losses['loss_diff']

            + self.lambda_decode * losses['loss_decode']

        )

        return losses



    def _decode_z_final(self, z_final):

        if self.vae_decoder is None:

            return None

        use_ckpt = (

            self.use_decode_checkpoint

            and self.training

            and torch.is_grad_enabled()

            and z_final.requires_grad

        )

        if self.stage1_latent_modulator is not None:

            def decode_path(z):

                z_mod = self.stage1_latent_modulator(z)

                return self.vae_decoder(z_mod)



            if use_ckpt:

                return checkpoint(decode_path, z_final, use_reentrant=False)

            return decode_path(z_final)

        if use_ckpt:

            return checkpoint(self.vae_decoder, z_final, use_reentrant=False)

        return self.vae_decoder(z_final)



    @torch.no_grad()

    def generate(

        self,

        pocket_ed,

        num_steps=1000,

        cfg_scale=1.5,

        ddim_steps=50,

        ddim_eta=0.0,

    ):

        del num_steps

        bsz = pocket_ed.shape[0]

        device = pocket_ed.device

        pocket_feat = self.pocket_encoder(pocket_ed)



        def model_fn(x_t, t):

            return self.diffusion_dit.forward_with_cfg(x_t, t, pocket_feat, cfg_scale)



        shape = (bsz, self.latent_channels, 6, 6, 6)

        z_final_norm = self.diffusion.ddim_sample_loop(

            model_fn,

            shape,

            device,

            num_steps=ddim_steps,

            eta=ddim_eta,

        )



        z_final = self._denormalize_z_final(z_final_norm)

        ligand_ed = self._decode_z_final(z_final)

        return ligand_ed, z_final

