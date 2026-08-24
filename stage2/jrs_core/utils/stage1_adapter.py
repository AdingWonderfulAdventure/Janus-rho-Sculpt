



import torch



from jrs_core.models.density_hybrid import JRSDensityHybrid





DEFAULT_STAGE1_CONFIG = {

    "latent_dim": 32,

    "skeleton_channels": 5,

    "grid_size": 6,

}





def get_stage1_config(stage1_ckpt):

    return stage1_ckpt.get("config", DEFAULT_STAGE1_CONFIG.copy())





def load_stage1_model(stage1_ckpt_path, device):

    stage1_ckpt = torch.load(stage1_ckpt_path, map_location="cpu", weights_only=False)

    stage1_config = get_stage1_config(stage1_ckpt)

    stage1_model = JRSDensityHybrid(stage1_config)

    stage1_model.load_state_dict(stage1_ckpt["model_state_dict"])

    stage1_model = stage1_model.to(device).eval()

    for param in stage1_model.parameters():

        param.requires_grad = False

    return stage1_model, stage1_config





@torch.no_grad()

def extract_stage1_latent_target(stage1_model, ligand_ed):

    enc_stage1 = stage1_model.encoder(

        ligand_ed,

        return_projection=False,

        return_aux=False,

        zeta_skeleton_override=None,

    )

    q_logits_skeleton = enc_stage1["q_logits_skeleton"]

    _, zeta_spatial_grid, _ = stage1_model.dvae_spatial(q_logits_skeleton)



    enc_output = stage1_model.encoder(

        ligand_ed,

        return_projection=False,

        return_aux=False,

        zeta_skeleton_override=zeta_spatial_grid,

        content_dropout_prob=0.0,

        use_null_content=False,

    )

    return enc_output["z_final"], {"target_name": "z_final", "zeta_skeleton": zeta_spatial_grid}





@torch.no_grad()

def extract_stage1_mu_zfinal_target(stage1_model, ligand_ed):

    enc_output = stage1_model.encoder(

        ligand_ed,

        return_projection=False,

        return_aux=False,

        zeta_skeleton_override=None,

        content_dropout_prob=0.0,

        use_null_content=False,

    )



    zeta_skeleton = torch.sigmoid(enc_output["logits_skeleton_grid"])

    z_final_mu, gate, support, z_struct, z_residual = stage1_model.encoder.gated_fusion(

        enc_output["mu_content"],

        zeta_skeleton,

        content_dropout_prob=0.0,

        use_null_content=False,

    )

    return z_final_mu, {

        "target_name": "z_final_from_mu_content",

        "zeta_skeleton": zeta_skeleton,

        "gate": gate,

        "support": support,

        "z_struct": z_struct,

        "z_residual": z_residual,

    }

