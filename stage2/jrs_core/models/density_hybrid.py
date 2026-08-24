



import torch

import torch.nn as nn

import torch.nn.functional as F

import numpy as np



from jrs_core.modules.hybrid_encoder import (

    HybridDualStreamEncoder,

    create_skeleton_mask

)





def _init_weights_decoder(module):

    

    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):

        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

        if module.bias is not None:

            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Linear):

        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')

        if module.bias is not None:

            nn.init.zeros_(module.bias)





from jrs_core.utils.skeleton_mask import (

    create_skeleton_mask_adaptive,

    create_skeleton_mask_atom_based_batch,

    create_skeleton_mask_4channel_batch,

)

from jrs_core.modules.dvae import DVAEPosteriorModule, DVAEFeatureModule

from jrs_core.modules.prior import HybridQBMGaussianPrior

from jrs_core.modules.se_block import SEBlock3D

from jrs_core.modules.preact_blocks import PreActResBlock3D, PreActResNeXtBlock3D

from jrs_core.modules.tinykan import TinyKAN

from jrs_core.utils.gradient_loss import SobelGradient3D, gradient_mse_loss, compute_data_driven_weight





class UniMolCLSSCRHead(nn.Module):

    



    def __init__(self, latent_dim=32, hidden_dim=256, teacher_dim=1536, num_heads=8):

        super().__init__()

        self.token_proj = nn.Sequential(

            nn.LayerNorm(latent_dim),

            nn.Linear(latent_dim, hidden_dim),

            nn.SiLU(),

        )

        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)

        self.out = nn.Sequential(

            nn.LayerNorm(hidden_dim),

            nn.Linear(hidden_dim, hidden_dim),

            nn.SiLU(),

            nn.Linear(hidden_dim, teacher_dim),

        )



    def forward(self, z):

        tokens = z.flatten(2).transpose(1, 2)

        tokens = self.token_proj(tokens)

        query = self.query.expand(z.size(0), -1, -1)

        pooled, _ = self.attn(query, tokens, tokens, need_weights=False)

        return self.out(pooled.squeeze(1))





class SimpleDecoder(nn.Module):

    

    def __init__(self, latent_dim=64):

        super().__init__()

        self.latent_dim = latent_dim



        

        self.up1 = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),

            nn.Conv3d(latent_dim, 128, kernel_size=3, padding=1)

        )

        self.up1_resblock = PreActResBlock3D(128)

        self.up1_resnext = PreActResNeXtBlock3D(128, cardinality=8, width_per_group=16)

        self.se1 = SEBlock3D(128, reduction=16)



        

        self.up2 = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),

            nn.Conv3d(128, 64, kernel_size=3, padding=1)

        )

        self.up2_resblock = PreActResBlock3D(64)

        self.se2 = SEBlock3D(64, reduction=16)



        

        self.up3 = nn.Sequential(

            nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),

            nn.Conv3d(64, 32, kernel_size=3, padding=1)

        )

        self.up3_resblock = PreActResBlock3D(32)

        self.se3 = SEBlock3D(32, reduction=8)



        

        self.final_norm = nn.GroupNorm(8, 32)

        self.final_relu = nn.SiLU(inplace=True)



        

        self.out_conv = nn.Conv3d(32, 1, kernel_size=1)



        

        self.apply(_init_weights_decoder)



    def forward(self, z_final):

        

        

        h = self.up1(z_final)  

        h = self.up1_resblock(h)

        h = self.up1_resnext(h)  

        h = self.se1(h)



        

        h = self.up2(h)  

        h = self.up2_resblock(h)

        h = self.se2(h)



        

        h = self.up3(h)  

        h = self.up3_resblock(h)

        h = self.se3(h)



        

        h = self.final_norm(h)

        h = self.final_relu(h)

        rho_l = self.out_conv(h)  

        rho_l = F.softplus(rho_l)  



        return rho_l





class JRSDensityHybrid(nn.Module):

    



    def __init__(self, config):

        super().__init__()



        

        self.latent_dim = config.get('latent_dim', 64)

        self.skeleton_channels = config.get('skeleton_channels', 5)  

        self.skeleton_channels_ebm = 4  

        self.grid_size = config.get('grid_size', 6)

        self.grid_shape = (self.skeleton_channels, self.grid_size, self.grid_size, self.grid_size)  

        self.grid_shape_ebm = (self.skeleton_channels_ebm, self.grid_size, self.grid_size, self.grid_size)  

        self.num_spatial = np.prod(self.grid_shape)  

        self.num_spatial_ebm = np.prod(self.grid_shape_ebm)  



        self.num_atom_types = config.get('num_atom_types', 4)  

        self.projection_dim = config.get('projection_dim', 128)

        self.beta = config.get('dvae_beta', 1.0)



        

        self.content_dropout_start = config.get('content_dropout_start', 0.0)  

        self.content_dropout_end = config.get('content_dropout_end', 0.7)      

        self.content_dropout_warmup = config.get('content_dropout_warmup', 10000)  

        self.content_dropout_prob = self.content_dropout_start  



        

        self.training_stage = 1



        

        self.encoder = HybridDualStreamEncoder(

            latent_dim=self.latent_dim,

            skeleton_channels=self.skeleton_channels,

            grid_size=self.grid_size,

            num_atom_types=self.num_atom_types,

            projection_dim=self.projection_dim,

            use_projection=config.get('use_projection', True),

            use_aux_head=config.get('use_aux_head', True)

        )



        

        

        self.dvae_spatial = DVAEPosteriorModule(

            beta=self.beta,

            grid_shape=self.grid_shape  

        )

        self.dvae_features = DVAEFeatureModule()



        

        

        self.hybrid_prior = HybridQBMGaussianPrior(

            grid_shape=self.grid_shape_ebm,  

            feature_dim=self.latent_dim,

            target_sparsity=config.get('target_sparsity', 0.10)

        )



        

        

        



        

        

        self.decoder = SimpleDecoder(latent_dim=self.latent_dim)



        

        self.latent_modulator = TinyKAN(self.latent_dim, K=5)



        

        

        self.lambda_recon = config.get('lambda_recon', 100.0)  

        self.lambda_recon_topk = config.get('lambda_recon_topk', 0.0)  

        self.recon_topk_ratio = config.get('recon_topk_ratio', 0.01)   

        self.lambda_kl_content = config.get('lambda_kl_content', 0.5)  

        self.lambda_mask = config.get('lambda_mask', 1.0)  

        self.lambda_dice = config.get('lambda_dice', 1.0)  

        self.lambda_aux = config.get('lambda_aux', 1000.0)  

        self.lambda_scr_cls = config.get('lambda_scr_cls', 0.0)

        self.scr_start_step = config.get('scr_start_step', 5000)

        self.scr_teacher_dim = config.get('scr_teacher_dim', 1536)

        self.scr_hidden_dim = config.get('scr_hidden_dim', 256)

        self.scr_head = None

        if self.lambda_scr_cls > 0:

            self.scr_head = UniMolCLSSCRHead(

                latent_dim=self.latent_dim,

                hidden_dim=self.scr_hidden_dim,

                teacher_dim=self.scr_teacher_dim,

            )



        

        self.lambda_grad = config.get('lambda_grad', 0.0)  

        self.sobel_gradient = None

        self.lambda_mcr = config.get('lambda_mcr', 0.0)

        self.mcr_start_step = config.get('mcr_start_step', 2000)

        self.mcr_warmup_steps = config.get('mcr_warmup_steps', 10000)

        self.mcr_alpha_medium = config.get('mcr_alpha_medium', 0.20)

        self.mcr_alpha_large = config.get('mcr_alpha_large', 0.50)

        self.mcr_grad_weight = config.get('mcr_grad_weight', 0.0)

        self.mcr_loss_clip = config.get('mcr_loss_clip', 5000.0)

        self.mcr_sample_prob = config.get('mcr_sample_prob', 0.5)

        if not 0.0 <= self.mcr_sample_prob <= 1.0:

            raise ValueError(f"mcr_sample_prob must be in [0, 1], got {self.mcr_sample_prob}")

        if self.lambda_grad > 0 or (self.lambda_mcr > 0 and self.mcr_grad_weight > 0):

            self.sobel_gradient = SobelGradient3D()



        

        self.lambda_kl_sparsity = config.get('lambda_kl_sparsity', 50.0)  

        self.target_sparsity = config.get('target_sparsity', 0.108)  

        self.sparsity_tolerance = config.get('sparsity_tolerance', 0.15)  



        

        self.lambda_ch123_sparsity = config.get('lambda_ch123_sparsity', 5000.0)

        self.ch123_target_sparsity = config.get('ch123_target_sparsity', 0.30)

        self.ch123_sparsity_tolerance = config.get('ch123_sparsity_tolerance', 0.05)



        

        self.lambda_ch123_consistency = config.get('lambda_ch123_consistency', 5.0)  



        

        

        

        

        

        self.lambda_entropy = config.get('lambda_entropy', 0.01)

        self.lambda_contrastive = config.get('lambda_contrastive', 0.005)



        

        

        self.lambda_h_var = config.get('lambda_h_var', 10.0)  



        

        

        self.lambda_J_row_var = config.get('lambda_J_row_var', 10.0)  



        

        

        self.lambda_edge = config.get('lambda_edge', 0.0)  



        

        

        

        

        self.lambda_res = config.get('lambda_res', 1e-3)

        self.fg_act_margin = config.get('fg_act_margin', 0.1)     



        

        self.lambda_skel_use = config.get('lambda_skel_use', 0.0)  

        self.skel_use_neg_ratio = config.get('skel_use_neg_ratio', 0.25)  

        self.skel_use_margin_rel = config.get('skel_use_margin_rel', 0.5)  

        self.skel_use_margin_abs = config.get('skel_use_margin_abs', 0.01)  

        self.skel_use_start_step = config.get('skel_use_start_step', 5000)  



        

        

        self.lambda_kl_content_end = config.get('lambda_kl_content_end', None)  

        self.kl_content_decay_steps = config.get('kl_content_decay_steps', 20000)  



        

        self.kl_warmup_steps = config.get('kl_warmup_steps', 5000)

        self.global_step = 0



        

        self.contrastive_delay_steps = config.get('contrastive_delay_steps', 2000)

        self.contrastive_warmup_steps = config.get('contrastive_warmup_steps', 1000)  



        

        self.j_weight_decay = config.get('j_weight_decay', 0.01)  

        self.j_max_norm = config.get('j_max_norm', None)  



        

        self.h_min_norm = config.get('h_min_norm', 35.0)  



        

        

        self.lambda_sparsity_match = config.get('lambda_sparsity_match', 100.0)



        

        

        self.mask_warmup_steps = config.get('mask_warmup_steps', 10000)  

        self.lambda_mask_start = config.get('lambda_mask_start', 0.1)  

        self.lambda_mask_end = self.lambda_mask  



        

        self.mask_anneal_start = config.get('mask_anneal_start', 0)  

        self.mask_anneal_steps = config.get('mask_anneal_steps', 5000)

        self.lambda_mask_floor = config.get('lambda_mask_floor', 2.5)



        

        

        

        self.dvae_beta_start = config.get('dvae_beta_start', None)  

        self.dvae_beta_end = config.get('dvae_beta_end', None)  

        self.dvae_beta_warmup_steps = config.get('dvae_beta_warmup_steps', 20000)  



        

        

        

        

        self.lambda_kl_content_end = config.get('lambda_kl_content_end', None)  

        self.kl_flat_steps = config.get('kl_flat_steps', 6000)  

        self.kl_anneal_end_steps = config.get('kl_anneal_end_steps', 18000)  



    def _decode_latent(self, latent):

        z_modulated = self.latent_modulator(latent)

        return self.decoder(z_modulated)



    def _mcr_dist(self, pred, target, valid_grid_mask=None):

        with torch.no_grad():

            weights = compute_data_driven_weight(

                target.detach(),

                W_base=0.1,

                W_fg_min=20.0,

                alpha=50.0,

            )

            if valid_grid_mask is not None:

                weights = weights * valid_grid_mask



        loss = (

            F.smooth_l1_loss(pred, target, reduction='none') * weights

        ).view(pred.size(0), -1).sum(dim=1).mean()



        if self.mcr_grad_weight > 0 and self.sobel_gradient is not None:

            grad_result = gradient_mse_loss(

                pred,

                target,

                sobel_module=self.sobel_gradient,

                W_base=1.0,

                W_fg_min=20.0,

                alpha=50.0,

                valid_mask=valid_grid_mask,

            )

            loss = loss + self.mcr_grad_weight * grad_result['loss_grad']

        return loss



    def _compute_mcr_loss(self, z_anchor, rho_anchor, valid_grid_mask=None):

        batch_size = z_anchor.size(0)

        if self.mcr_sample_prob <= 0:

            return z_anchor.sum() * 0.0

        if self.mcr_sample_prob < 1.0:

            sample_mask = torch.rand(batch_size, device=z_anchor.device) < self.mcr_sample_prob

            if not sample_mask.any():

                return z_anchor.sum() * 0.0

            z_anchor = z_anchor[sample_mask]

            rho_anchor = rho_anchor[sample_mask]

            if valid_grid_mask is not None:

                valid_grid_mask = valid_grid_mask[sample_mask]



        delta = torch.randn_like(z_anchor)

        rms = z_anchor.detach().pow(2).mean(dim=(1, 2, 3, 4), keepdim=True).sqrt().clamp_min(1e-6)

        z_medium = z_anchor + self.mcr_alpha_medium * rms * delta

        z_large = z_anchor + self.mcr_alpha_large * rms * delta



        rho_medium = self._decode_latent(z_medium)

        rho_large = self._decode_latent(z_large)



        loss_medium = self._mcr_dist(rho_medium, rho_anchor.detach(), valid_grid_mask)

        loss_large = self._mcr_dist(rho_large, rho_medium.detach(), valid_grid_mask)

        return loss_medium + loss_large



    def _get_mcr_weight(self):

        if self.lambda_mcr <= 0 or self.global_step < self.mcr_start_step:

            return 0.0

        if self.mcr_warmup_steps <= 0:

            return self.lambda_mcr

        progress = min(1.0, (self.global_step - self.mcr_start_step) / self.mcr_warmup_steps)

        return self.lambda_mcr * progress



    def forward(

        self,

        ligand_ed,

        skeleton_mask=None,

        coords_list=None,  

        atom_types_list=None,  

        atom_labels_6x6x6=None,

        atom_weights_6x6x6=None,  

        unimol_cls=None,

        unimol_cls_mask=None,

        qbm_sampler=None,

        return_details=False,

        target_ligand_ed=None,

        valid_grid_mask=None,

        compute_kl_metrics=True,

        compute_scr_loss=False,

    ):

        

        B = ligand_ed.size(0)

        device = ligand_ed.device

        recon_target = ligand_ed if target_ligand_ed is None else target_ligand_ed

        if valid_grid_mask is not None:

            valid_grid_mask = valid_grid_mask.to(device=device, dtype=recon_target.dtype).clamp(0, 1)



        

        current_beta = self._update_dvae_beta()



        

        if self.training:

            progress = min(1.0, self.global_step / max(1, self.content_dropout_warmup))

            self.content_dropout_prob = (
                self.content_dropout_start
                + (self.content_dropout_end - self.content_dropout_start) * progress
            )



        

        

        need_aux = (atom_labels_6x6x6 is not None)



        

        enc_output_stage1 = self.encoder(

            ligand_ed,

            return_projection=False,  

            return_aux=False,         

            zeta_skeleton_override=None  

        )



        q_logits_skeleton = enc_output_stage1['q_logits_skeleton']  

        logits_skeleton_grid = enc_output_stage1['logits_skeleton_grid']  

        mu_content = enc_output_stage1['mu_content']

        logvar_content = enc_output_stage1['logvar_content']



        

        

        spatial_mixture, zeta_spatial_grid_soft, zeta_spatial_flat_soft = self.dvae_spatial(q_logits_skeleton)

        



        

        zeta_ch0 = zeta_spatial_grid_soft[:, 0:1]  

        zeta_ch1_4 = zeta_spatial_grid_soft[:, 1:5]  

        zeta_ch1_4_flat = zeta_ch1_4.reshape(B, -1)  



        

        zeta_spatial_grid = zeta_spatial_grid_soft  

        zeta_spatial_flat = zeta_spatial_flat_soft  



        

        

        enc_output = self.encoder(

            ligand_ed,

            return_projection=False,

            return_aux=need_aux,

            zeta_skeleton_override=zeta_spatial_grid,  

            content_dropout_prob=self.content_dropout_prob  

        )



        z_final = enc_output['z_final']  

        gate = enc_output['gate']  

        support = enc_output['support']  



        

        

        

        



        

        

        

        z_modulated = self.latent_modulator(z_final)  



        

        rho_l_recon = self.decoder(z_modulated)  



        

        losses = {}



        

        

        recon_weights = compute_data_driven_weight(recon_target, W_base=0.1, W_fg_min=50.0, alpha=100.0)



        loss_recon_raw = F.mse_loss(rho_l_recon, recon_target, reduction='none')  

        loss_recon_weighted = loss_recon_raw * recon_weights

        if valid_grid_mask is not None:

            loss_recon_weighted = loss_recon_weighted * valid_grid_mask

        loss_recon_sum = loss_recon_weighted.view(B, -1).sum(dim=1).mean()



        

        if self.lambda_recon_topk > 0:

            flat = loss_recon_weighted.view(B, -1)  

            k = max(1, int(flat.size(1) * self.recon_topk_ratio))

            topk_vals, _ = flat.topk(k, dim=1)  

            topk_sum = topk_vals.sum(dim=1).mean()

        else:

            topk_sum = torch.tensor(0.0, device=device)



        

        total_mse_sum = loss_recon_sum + topk_sum



        

        loss_recon_total = total_mse_sum



        losses['loss_recon'] = loss_recon_total

        losses['loss_recon_mse'] = loss_recon_total

        losses['loss_recon_topk'] = topk_sum



        

        with torch.no_grad():

            roi_mask = (recon_target > 0.001).float()

            if valid_grid_mask is not None:

                roi_mask = roi_mask * valid_grid_mask

            roi_count = roi_mask.sum()

            if roi_count > 0:

                loss_recon_roi = (loss_recon_raw * roi_mask).sum() / roi_count

            else:

                loss_recon_roi = loss_recon_total

            losses['loss_recon_roi'] = loss_recon_roi



        

        if self.lambda_grad > 0 and self.sobel_gradient is not None:

            grad_result = gradient_mse_loss(

                rho_l_recon,

                recon_target,

                sobel_module=self.sobel_gradient,

                W_base=1.0,

                W_fg_min=50.0,

                alpha=100.0,

                valid_mask=valid_grid_mask,

            )

            losses['loss_grad'] = grad_result['loss_grad']

            losses['grad_mag_pred'] = grad_result['grad_mag_pred']

            losses['grad_mag_target'] = grad_result['grad_mag_target']

            losses['grad_ratio'] = grad_result['grad_ratio']

        else:

            losses['loss_grad'] = torch.tensor(0.0, device=device)

            losses['grad_mag_pred'] = torch.tensor(0.0, device=device)

            losses['grad_mag_target'] = torch.tensor(0.0, device=device)

            losses['grad_ratio'] = torch.tensor(1.0, device=device)



        

        loss_kl_content = self._compute_kl_gaussian(mu_content, logvar_content)

        kl_weight_content = self._get_kl_weight(device)

        losses['loss_kl_content'] = loss_kl_content

        losses['kl_weight_content'] = kl_weight_content



        

        

        logits_ch1_4 = logits_skeleton_grid[:, 1:5].reshape(B, -1)  

        if compute_kl_metrics:

            loss_entropy_term, loss_contrastive = self._compute_kl_skeleton(

                spatial_mixture,

                zeta_ch1_4_flat,  

                logits_ch1_4,     

                qbm_sampler=qbm_sampler

            )

        else:

            loss_entropy_term = torch.tensor(0.0, device=device)

            loss_contrastive = torch.tensor(0.0, device=device)

        kl_weight = self._get_kl_weight(device)

        losses['loss_entropy_term'] = loss_entropy_term      

        losses['loss_contrastive'] = loss_contrastive        

        losses['energy_gap_skeleton'] = loss_entropy_term + loss_contrastive  

        losses['kl_weight'] = kl_weight



        

        

        if skeleton_mask is None:

            if coords_list is not None:

                

                mask_1ch = create_skeleton_mask_atom_based_batch(

                    coords_list, atom_radius=1.5,

                    atom_types_list=atom_types_list

                ).to(device)  



                if self.skeleton_channels == 5:

                    

                    skeleton_mask = torch.cat([

                        mask_1ch,  

                        torch.zeros_like(mask_1ch).expand(-1, 4, -1, -1, -1)  

                    ], dim=1)  

                else:

                    skeleton_mask = mask_1ch

            else:

                

                mask_1ch = create_skeleton_mask_adaptive(recon_target, target_activation=0.15)

                if self.skeleton_channels == 5:

                    skeleton_mask = torch.cat([

                        mask_1ch,

                        torch.zeros_like(mask_1ch).expand(-1, 4, -1, -1, -1)

                    ], dim=1)

                else:

                    skeleton_mask = mask_1ch



        loss_mask = self._compute_mask_loss(logits_skeleton_grid, skeleton_mask)

        mask_weight = self._get_mask_weight(device)

        losses['loss_mask'] = loss_mask

        losses['mask_weight'] = mask_weight



        

        



        

        ch0_probs = torch.sigmoid(logits_skeleton_grid[:, 0])  

        ch0_rate = ch0_probs.mean()



        target = self.target_sparsity

        tol = self.sparsity_tolerance

        upper_bound = target + tol

        lower_bound = max(0.0, target - tol)



        dist_high = torch.clamp(ch0_rate - upper_bound, min=0.0)

        dist_low = torch.clamp(lower_bound - ch0_rate, min=0.0)

        loss_kl_sparsity = dist_high**2 + dist_low**2



        losses['loss_kl_sparsity'] = loss_kl_sparsity



        

        current_rate = zeta_spatial_grid.mean(dim=(0, 2, 3, 4))  



        

        if self.skeleton_channels == 5 and self.lambda_ch123_sparsity > 0:

            ch1_4_probs = torch.sigmoid(logits_skeleton_grid[:, 1:5])  

            ch1_4_rates = ch1_4_probs.mean(dim=(0, 2, 3, 4))  



            ch123_target = self.ch123_target_sparsity

            ch123_tol = self.ch123_sparsity_tolerance

            ch123_upper = ch123_target + ch123_tol

            ch123_lower = max(0.0, ch123_target - ch123_tol)



            ch1_4_dist_high = torch.clamp(ch1_4_rates - ch123_upper, min=0.0)

            ch1_4_dist_low = torch.clamp(ch123_lower - ch1_4_rates, min=0.0)

            loss_ch123_sparsity = (ch1_4_dist_high + ch1_4_dist_low).sum()



            losses['loss_ch123_sparsity'] = loss_ch123_sparsity

            losses['ch123_rate'] = ch1_4_rates.mean()

            losses['ch123_rates_per_channel'] = ch1_4_rates

        else:

            loss_ch123_sparsity = torch.tensor(0.0, device=device)

            losses['loss_ch123_sparsity'] = loss_ch123_sparsity



        

        

        if self.skeleton_channels == 5 and self.lambda_ch123_consistency > 0:

            ch0_probs = torch.sigmoid(logits_skeleton_grid[:, 0:1])  

            ch0_bg_mask = (ch0_probs < 0.5).float()  



            

            ch1_4_logits = logits_skeleton_grid[:, 1:5]  

            ch1_4_positive_at_bg = F.relu(ch1_4_logits) * ch0_bg_mask

            loss_ch123_consistency = ch1_4_positive_at_bg.mean()



            losses['loss_ch123_consistency'] = loss_ch123_consistency

        else:

            loss_ch123_consistency = torch.tensor(0.0, device=device)

            losses['loss_ch123_consistency'] = loss_ch123_consistency



        

        

        if self.lambda_edge > 0:

            edge_mask = torch.ones(6, 6, 6, dtype=torch.bool, device=device)

            edge_mask[1:5, 1:5, 1:5] = False



            edge_activation = zeta_spatial_grid[:, :, edge_mask].mean()

            loss_edge = edge_activation



            center_mask = ~edge_mask

            center_activation = zeta_spatial_grid[:, :, center_mask].mean()

            losses['edge_activation'] = edge_activation

            losses['center_activation'] = center_activation

        else:

            loss_edge = torch.tensor(0.0, device=device)

            losses['edge_activation'] = torch.tensor(0.0, device=device)

            losses['center_activation'] = zeta_spatial_grid.mean()



        losses['loss_edge'] = loss_edge



        

        

        z_residual = enc_output['z_residual']  

        loss_res = (gate * z_residual).abs().mean()

        losses['loss_res'] = loss_res



        

        losses['gate_mean'] = gate.mean()

        losses['gate_fg_mean'] = (gate * skeleton_mask[:, 0:1]).sum() / (skeleton_mask[:, 0:1].sum() + 1e-8)

        losses['support_mean'] = support.mean()

        losses['support_fg_mean'] = (support * skeleton_mask[:, 0:1]).sum() / (skeleton_mask[:, 0:1].sum() + 1e-8)



        

        

        zeta_mean = zeta_spatial_grid.mean()  

        zeta_per_channel = zeta_spatial_grid.mean(dim=(0, 2, 3, 4))  

        

        zeta_binary = (zeta_spatial_grid > 0.5).float()

        zeta_per_channel_binary = zeta_binary.mean(dim=(0, 2, 3, 4))  



        

        losses['activation_rate'] = zeta_per_channel_binary[0] if len(zeta_per_channel_binary) > 0 else zeta_binary.mean()

        losses['activation_rate_all'] = zeta_mean  

        losses['activation_rate_soft'] = zeta_spatial_grid_soft.mean()

        losses['activation_rate_logits'] = torch.sigmoid(q_logits_skeleton).mean()

        losses['entropy_total'] = zeta_mean * self.num_spatial  

        losses['q_per_channel'] = zeta_per_channel_binary  

        losses['q_per_channel_soft'] = zeta_per_channel  



        

        

        

        q_skeleton_soft = torch.sigmoid(q_logits_skeleton)  

        entropy_per_bit = -(q_skeleton_soft * torch.log(q_skeleton_soft + 1e-10) +

                           (1 - q_skeleton_soft) * torch.log(1 - q_skeleton_soft + 1e-10))  

        loss_entropy = entropy_per_bit.sum(dim=1).mean()  

        losses['loss_entropy'] = loss_entropy



        

        if need_aux and 'pred_atom_logits' in enc_output:

            pred_atom_density = enc_output['pred_atom_logits']  

            loss_aux = self._compute_aux_loss(pred_atom_density, atom_labels_6x6x6, atom_weights_6x6x6)

            losses['loss_aux'] = loss_aux

        else:

            losses['loss_aux'] = torch.tensor(0.0, device=device)



        if (

            self.scr_head is not None

            and (self.training or compute_scr_loss)

            and self.global_step >= self.scr_start_step

            and unimol_cls is not None

        ):

            pred_cls = self.scr_head(z_final)

            target_cls = unimol_cls.to(device=device, dtype=pred_cls.dtype)

            loss_per_sample = 1.0 - F.cosine_similarity(

                F.normalize(pred_cls, dim=-1),

                F.normalize(target_cls.detach(), dim=-1),

                dim=-1,

            )

            if unimol_cls_mask is not None:

                scr_mask = unimol_cls_mask.to(device=device, dtype=loss_per_sample.dtype)

                losses['loss_scr_cls'] = (loss_per_sample * scr_mask).sum() / scr_mask.sum().clamp_min(1.0)

            else:

                losses['loss_scr_cls'] = loss_per_sample.mean()

        else:

            losses['loss_scr_cls'] = torch.tensor(0.0, device=device)



        lambda_mcr_effective = self._get_mcr_weight()

        if lambda_mcr_effective > 0 and self.training:

            losses['loss_mcr'] = self._compute_mcr_loss(z_final, rho_l_recon, valid_grid_mask)

            if self.mcr_loss_clip is not None and self.mcr_loss_clip > 0:

                losses['loss_mcr'] = losses['loss_mcr'].clamp(max=self.mcr_loss_clip)

        else:

            losses['loss_mcr'] = torch.tensor(0.0, device=device)

        losses['lambda_mcr_effective'] = torch.tensor(lambda_mcr_effective, dtype=torch.float32, device=device)



        

        if self.lambda_skel_use > 0 and self.training and B >= 2 and self.global_step >= self.skel_use_start_step:

            

            shift = torch.randint(1, B, (1,), device=device).item()

            skel_wrong = zeta_spatial_grid.roll(shifts=shift, dims=0).detach()



            

            n_neg = max(1, int(B * self.skel_use_neg_ratio))

            neg_indices = torch.randperm(B, device=device)[:n_neg]



            

            z_content_sub = enc_output['z_content'][neg_indices]

            skel_wrong_sub = skel_wrong[neg_indices]

            target_sub = recon_target[neg_indices]



            

            z_final_wrong, _, _, _, _ = self.encoder.gated_fusion(z_content_sub, skel_wrong_sub)

            z_mod_wrong = self.latent_modulator(z_final_wrong)

            rho_wrong = self.decoder(z_mod_wrong)



            

            weights_sub = recon_weights[neg_indices]

            l_wrong = (F.mse_loss(rho_wrong, target_sub, reduction='none') * weights_sub).view(len(neg_indices), -1).sum(dim=1)

            l_true = loss_recon_weighted[neg_indices].view(len(neg_indices), -1).sum(dim=1)



            

            r = self.skel_use_margin_rel

            m = self.skel_use_margin_abs

            loss_skel_use = F.relu(((1 + r) * l_true + m - l_wrong) / (l_true.detach() + 1e-8)).mean()



            losses['loss_skel_use'] = loss_skel_use

            losses['skel_use_gap'] = (l_wrong - l_true).mean()

        else:

            losses['loss_skel_use'] = torch.tensor(0.0, device=device)

            losses['skel_use_gap'] = torch.tensor(0.0, device=device)



        

        

        h_var = self.hybrid_prior.h.var()

        losses['loss_h_var'] = h_var

        losses['h_std'] = self.hybrid_prior.h.std()  



        

        

        J_row_strength = self.hybrid_prior.J.abs().sum(dim=1)  

        J_row_var = J_row_strength.var()

        losses['loss_J_row_var'] = J_row_var

        losses['J_row_std'] = J_row_strength.std()  



        

        

        lambda_kl_content_effective = self._get_kl_content_weight()

        losses['lambda_kl_content_effective'] = lambda_kl_content_effective  



        

        delay = self.contrastive_delay_steps

        warmup = self.contrastive_warmup_steps

        if self.global_step < delay:

            contrastive_weight = 0.0

        elif self.global_step < delay + warmup:

            contrastive_weight = (self.global_step - delay) / warmup

        else:

            contrastive_weight = 1.0

        losses['contrastive_weight'] = contrastive_weight  



        loss_total = (

            

            self.lambda_recon * loss_recon_total

            

            + self.lambda_grad * losses['loss_grad']

            

            + lambda_kl_content_effective * kl_weight_content * loss_kl_content

            

            + self.lambda_entropy * kl_weight * loss_entropy_term        

            + self.lambda_contrastive * kl_weight * contrastive_weight * loss_contrastive     

            

            + mask_weight * loss_mask

            + self.lambda_aux * losses['loss_aux']

            + self.lambda_scr_cls * losses['loss_scr_cls']

            + lambda_mcr_effective * losses['loss_mcr']

            

            + self.lambda_kl_sparsity * loss_kl_sparsity

            

            + self.lambda_ch123_sparsity * loss_ch123_sparsity

            + self.lambda_ch123_consistency * loss_ch123_consistency

            

            + self.lambda_edge * loss_edge

            

            + self.lambda_h_var * h_var

            

            + self.lambda_J_row_var * J_row_var

            

            + self.lambda_res * loss_res

            

            + self.lambda_skel_use * losses['loss_skel_use']

        )



        losses['loss'] = loss_total



        

        if return_details:

            losses['rho_l_recon'] = rho_l_recon

            losses['z_final'] = z_final

            losses['z_content'] = enc_output['z_content']

            losses['gate'] = gate  

            losses['support'] = support  

            losses['zeta_spatial_grid'] = zeta_spatial_grid



            

            losses['logits_skeleton_grid'] = logits_skeleton_grid  



            

            if 'pred_atom_logits' in enc_output:

                losses['pred_atom_logits'] = enc_output['pred_atom_logits']  



            

            losses['z_skeleton'] = zeta_spatial_flat  

            losses['q_logits_skeleton'] = q_logits_skeleton  

            losses['current_beta'] = current_beta  

            losses['skeleton_mask'] = skeleton_mask  



            

            losses['mu_content'] = mu_content

            losses['logvar_content'] = logvar_content



            

            if hasattr(self, '_energy_gap_debug_info'):

                losses['kl_details'] = self._energy_gap_debug_info



        

        



        return losses



    def _compute_kl_gaussian(self, mu, logvar):

        

        B = mu.size(0)

        kl_per_element = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)

        kl_per_sample = kl_per_element.view(B, -1).sum(dim=1)

        kl = kl_per_sample.mean()

        return kl



    def _compute_kl_skeleton(self, spatial_mixture, zeta_flat, q_logits, qbm_sampler=None):

        

        B = zeta_flat.size(0)

        device = zeta_flat.device



        

        debug_info = {}



        

        q = torch.sigmoid(q_logits)  



        

        debug_info['q_logits_mean'] = q_logits.mean()

        debug_info['q_logits_std'] = q_logits.std()

        debug_info['q_logits_min'] = q_logits.min()

        debug_info['q_logits_max'] = q_logits.max()



        

        debug_info['q_mean'] = q.mean()

        debug_info['q_std'] = q.std()

        debug_info['q_activation_rate'] = (q > 0.5).float().mean()



        

        

        

        entropy_bernoulli = -(q * torch.log(q + 1e-10) + (1 - q) * torch.log(1 - q + 1e-10))

        entropy = entropy_bernoulli.sum(dim=1)  



        

        debug_info['entropy_per_bit'] = entropy_bernoulli.mean()  

        debug_info['entropy_total'] = entropy.mean()  



        

        



        

        

        

        

        

        



        

        

        

        

        

        



        

        zeta_hard = (zeta_flat > 0.5).float()  

        zeta_for_energy = zeta_hard - zeta_flat.detach() + zeta_flat  

        energy_positive = self.hybrid_prior.hamiltonian_spatial(zeta_for_energy)  



        

        debug_info['zeta_mean'] = zeta_flat.mean()  

        debug_info['zeta_std'] = zeta_flat.std()

        debug_info['zeta_min'] = zeta_flat.min()

        debug_info['zeta_max'] = zeta_flat.max()

        debug_info['zeta_soft_activation_rate'] = (zeta_flat > 0.5).float().mean()  



        

        debug_info['energy_pos_mean'] = energy_positive.mean()

        debug_info['energy_pos_std'] = energy_positive.std()

        debug_info['energy_pos_min'] = energy_positive.min()

        debug_info['energy_pos_max'] = energy_positive.max()



        

        

        if qbm_sampler is not None:

            with torch.no_grad():

                

                zeta_prior = qbm_sampler.sample(

                    B,

                    z_posterior=None,

                    posterior_inject_ratio=0.0

                )  

            

            

            zeta_prior = zeta_prior.detach().to(device)

        else:

            

            import warnings

            warnings.warn("QBMSampler not provided. Using zeros for prior samples. KL will be inaccurate.")

            zeta_prior = torch.zeros_like(zeta_flat)



        

        energy_negative = self.hybrid_prior.hamiltonian_spatial(zeta_prior)  



        

        debug_info['zeta_prior_mean'] = zeta_prior.mean()

        debug_info['zeta_prior_std'] = zeta_prior.std()

        debug_info['zeta_prior_min'] = zeta_prior.min()

        debug_info['zeta_prior_max'] = zeta_prior.max()

        debug_info['zeta_prior_activation_rate'] = (zeta_prior > 0.5).float().mean()



        

        debug_info['energy_neg_mean'] = energy_negative.mean()

        debug_info['energy_neg_std'] = energy_negative.std()

        debug_info['energy_neg_min'] = energy_negative.min()

        debug_info['energy_neg_max'] = energy_negative.max()



        

        debug_info['J_norm'] = self.hybrid_prior.J.norm()

        debug_info['J_mean'] = self.hybrid_prior.J.mean()

        debug_info['J_std'] = self.hybrid_prior.J.std()

        debug_info['h_norm'] = self.hybrid_prior.h.norm()

        debug_info['h_mean'] = self.hybrid_prior.h.mean()

        debug_info['h_std'] = self.hybrid_prior.h.std()



        

        

        

        

        



        loss_entropy_term = -entropy.mean()  



        

        

        

        E_q = energy_positive.mean()

        E_p = energy_negative.mean()



        

        loss_energy_diff = E_q - E_p



        

        

        

        

        

        

        

        

        



        

        

        

        field_q = self.hybrid_prior.h + torch.matmul(zeta_hard.detach(), self.hybrid_prior.J)  



        

        

        B_kl = field_q.size(0)

        field_q_grid = field_q.view(B_kl, 4, 216)

        expected_activation_grid = F.softmax(field_q_grid, dim=1)  

        expected_activation = expected_activation_grid.view(B_kl, -1)  



        

        q_logits_grid = q_logits.view(B_kl, 4, 216)  

        q_probs_grid = F.softmax(q_logits_grid, dim=1)  

        q_probs_flat = q_probs_grid.view(B_kl, -1)  

        target_activation = q_probs_flat.detach().mean()  



        

        loss_sparsity_proxy = F.mse_loss(expected_activation.mean(), target_activation)



        

        buffer_activation = zeta_prior.mean()  

        posterior_activation = target_activation

        debug_info['buffer_activation'] = buffer_activation

        debug_info['posterior_activation'] = posterior_activation

        debug_info['expected_activation'] = expected_activation.mean()  

        debug_info['loss_sparsity_match'] = loss_sparsity_proxy



        

        loss_contrastive = loss_energy_diff + self.lambda_sparsity_match * loss_sparsity_proxy



        

        kl = loss_entropy_term + loss_contrastive



        

        debug_info['kl_term_entropy'] = loss_entropy_term

        debug_info['kl_term_contrastive'] = loss_contrastive

        debug_info['kl_final'] = kl



        

        self._energy_gap_debug_info = {

            'entropy_q': entropy.mean(),           

            'energy_pos': energy_positive.mean(),  

            'energy_neg': energy_negative.mean(),  

            'loss_entropy_term': loss_entropy_term,    

            'loss_contrastive': loss_contrastive,      

            'loss_sparsity_match': loss_sparsity_proxy,  

            'buffer_activation': buffer_activation,      

            'posterior_activation': posterior_activation,  

            'expected_activation': expected_activation.mean(),  

            'z_prior': zeta_prior,

            

            'debug': debug_info

        }



        

        return loss_entropy_term, loss_contrastive



    def _compute_mask_loss(self, logits, target):

        

        B = logits.shape[0]



        

        logits_ch0 = logits[:, 0:1]  

        target_ch0 = target[:, 0:1]  



        

        loss_bce = F.binary_cross_entropy_with_logits(logits_ch0, target_ch0)



        

        pred_ch0 = torch.sigmoid(logits_ch0)

        smooth = 1e-6



        p = pred_ch0.reshape(B, -1)  

        t = target_ch0.reshape(B, -1)  



        intersection = (p * t).sum(dim=1)  

        cardinality = p.sum(dim=1) + t.sum(dim=1)  



        dice = (2. * intersection + smooth) / (cardinality + smooth)

        loss_dice = 1.0 - dice.mean()



        

        loss = loss_bce + self.lambda_dice * loss_dice



        return loss



    def _compute_aux_loss(self, pred_density, target_labels, weights=None):

        

        device = pred_density.device



        

        channel_weights = torch.tensor([1.0, 4.6, 2.6, 8.0], device=device)

        channel_weights = channel_weights / channel_weights.mean()  

        channel_weights = channel_weights.view(1, 4, 1, 1, 1)



        

        mse = (pred_density - target_labels) ** 2 * channel_weights



        if weights is not None:

            weighted_mse = mse * weights

            loss = weighted_mse.sum() / weights.sum()

        else:

            loss = mse.mean()



        return loss



    def _get_kl_weight(self, device):

        

        if self.global_step >= self.kl_warmup_steps:

            weight = 1.0

        else:

            weight = self.global_step / self.kl_warmup_steps



        

        return torch.tensor(weight, dtype=torch.float32, device=device)



    def _get_mask_weight(self, device):

        

        step = self.global_step



        if step < self.mask_warmup_steps:

            

            progress = step / self.mask_warmup_steps

            weight = self.lambda_mask_start + (self.lambda_mask_end - self.lambda_mask_start) * progress

        elif self.mask_anneal_start > 0 and step >= self.mask_anneal_start:

            

            anneal_progress = min(1.0, (step - self.mask_anneal_start) / self.mask_anneal_steps)

            weight = self.lambda_mask_end + (self.lambda_mask_floor - self.lambda_mask_end) * anneal_progress

        else:

            

            weight = self.lambda_mask_end



        return torch.tensor(weight, dtype=torch.float32, device=device)



    def _get_dvae_beta(self):

        

        

        if self.dvae_beta_start is None or self.dvae_beta_end is None:

            return self.beta



        if self.global_step >= self.dvae_beta_warmup_steps:

            return self.dvae_beta_end

        else:

            

            progress = self.global_step / self.dvae_beta_warmup_steps

            return self.dvae_beta_start + (self.dvae_beta_end - self.dvae_beta_start) * progress



    def _update_dvae_beta(self):

        

        current_beta = self._get_dvae_beta()

        self.dvae_spatial.set_beta(current_beta)

        return current_beta



    def _get_kl_content_weight(self):

        

        import math



        if self.lambda_kl_content_end is None:

            return self.lambda_kl_content



        target = self.lambda_kl_content_end



        if self.global_step < self.kl_flat_steps:

            return 0.0

        elif self.global_step < self.kl_anneal_end_steps:

            progress = (self.global_step - self.kl_flat_steps) / (self.kl_anneal_end_steps - self.kl_flat_steps)

            cosine_rise = 0.5 * (1 - math.cos(math.pi * progress))

            return target * cosine_rise

        else:

            return target



    def set_training_stage(self, stage):

        

        assert stage in [1, 2], "Stage must be 1 or 2"

        self.training_stage = stage
