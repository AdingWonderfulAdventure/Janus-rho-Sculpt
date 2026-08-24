import torch

import torch.nn as nn

import torch.nn.functional as F



from jrs_core.models.stage2.embeddings import Fixed3DSinusoidalPE, TimestepEmbedding





def modulate(x, shift, scale):

    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)





class GridRelativeDistanceBias(nn.Module):

    def __init__(self, heads, num_rbf=32):

        super().__init__()

        self.heads = heads

        self.num_rbf = num_rbf

        self.mlp = nn.Sequential(

            nn.Linear(num_rbf, num_rbf),

            nn.SiLU(),

            nn.Linear(num_rbf, heads),

        )

        nn.init.zeros_(self.mlp[-1].weight)

        nn.init.zeros_(self.mlp[-1].bias)



    def forward(self, rbf_feat, dtype=None):

        bias = self.mlp(rbf_feat)

        bias = bias.permute(2, 0, 1).unsqueeze(0)

        if dtype is not None:

            bias = bias.to(dtype=dtype)

        return bias





class Attention(nn.Module):

    def __init__(self, dim, heads=8, dropout=0.0, rel_pos_num_rbf=None):

        super().__init__()

        self.heads = heads

        self.head_dim = dim // heads

        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=False)

        self.proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)

        self.rel_bias = (

            GridRelativeDistanceBias(heads, rel_pos_num_rbf)

            if rel_pos_num_rbf is not None and rel_pos_num_rbf > 0 else None

        )



    def forward(self, x, rel_pos_rbf=None):

        bsz, num_tokens, dim = x.shape

        qkv = self.qkv(x).reshape(bsz, num_tokens, 3, self.heads, self.head_dim)

        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if self.rel_bias is not None:

            if rel_pos_rbf is None:

                raise ValueError('Relative distance bias requires rel_pos_rbf.')

            if rel_pos_rbf.shape[:2] != (num_tokens, num_tokens):

                raise ValueError(

                    f'Relative distance bias shape {tuple(rel_pos_rbf.shape)} '

                    f'does not match attention tokens {(num_tokens, num_tokens)}.'

                )

            attn = attn + self.rel_bias(rel_pos_rbf, dtype=attn.dtype)

        attn = attn.softmax(dim=-1)

        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(bsz, num_tokens, dim)

        return self.proj(out)





class CrossAttention(nn.Module):

    def __init__(self, dim, heads=8, dropout=0.0, rel_pos_num_rbf=None):

        super().__init__()

        self.heads = heads

        self.head_dim = dim // heads

        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=False)

        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)

        self.proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)

        self.rel_bias = (

            GridRelativeDistanceBias(heads, rel_pos_num_rbf)

            if rel_pos_num_rbf is not None and rel_pos_num_rbf > 0 else None

        )



    def forward(self, x, context, rel_pos_rbf=None):

        bsz, num_tokens, dim = x.shape

        q = self.q_proj(x).reshape(bsz, num_tokens, self.heads, self.head_dim)

        q = q.transpose(1, 2)



        ctx_tokens = context.shape[1]

        kv = self.kv_proj(context).reshape(bsz, ctx_tokens, 2, self.heads, self.head_dim)

        kv = kv.permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]



        attn = (q @ k.transpose(-2, -1)) * self.scale

        if self.rel_bias is not None:

            if rel_pos_rbf is None:

                raise ValueError('Relative distance bias requires rel_pos_rbf.')

            if rel_pos_rbf.shape[:2] != (num_tokens, ctx_tokens):

                raise ValueError(

                    f'Relative distance bias shape {tuple(rel_pos_rbf.shape)} '

                    f'does not match cross-attention tokens {(num_tokens, ctx_tokens)}.'

                )

            attn = attn + self.rel_bias(rel_pos_rbf, dtype=attn.dtype)

        attn = attn.softmax(dim=-1)

        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(bsz, num_tokens, dim)

        return self.proj(out)





class FFN(nn.Module):

    def __init__(self, dim, mult=4, dropout=0.0):

        super().__init__()

        hidden_dim = int(dim * mult)

        self.net = nn.Sequential(

            nn.Linear(dim, hidden_dim),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_dim, dim),

            nn.Dropout(dropout),

        )



    def forward(self, x):

        return self.net(x)





class AdaLNZeroBlock(nn.Module):

    def __init__(

        self,

        dim,

        cond_dim=None,

        heads=8,

        mlp_mult=4,

        dropout=0.0,

        use_cross_attn=False,

        rel_pos_num_rbf=None,

    ):

        super().__init__()

        cond_dim = dim if cond_dim is None else cond_dim

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)

        self.attn = Attention(dim, heads=heads, dropout=dropout, rel_pos_num_rbf=rel_pos_num_rbf)

        self.ffn = FFN(dim, mult=mlp_mult, dropout=dropout)

        self.use_cross_attn = use_cross_attn

        if use_cross_attn:

            self.norm_cross_q = nn.LayerNorm(dim, elementwise_affine=False)

            self.norm_cross_kv = nn.LayerNorm(dim, elementwise_affine=False)

            self.cross_attn = CrossAttention(dim, heads=heads, dropout=dropout, rel_pos_num_rbf=rel_pos_num_rbf)

            self.cross_modulation = nn.Sequential(

                nn.SiLU(),

                nn.Linear(cond_dim, 3 * dim),

            )

            nn.init.zeros_(self.cross_modulation[-1].weight)

            nn.init.zeros_(self.cross_modulation[-1].bias)

        self.modulation = nn.Sequential(

            nn.SiLU(),

            nn.Linear(cond_dim, 6 * dim),

        )

        nn.init.zeros_(self.modulation[-1].weight)

        nn.init.zeros_(self.modulation[-1].bias)



    def forward(self, x, cond_emb, context=None, rel_pos_rbf=None):

        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(cond_emb).chunk(6, dim=-1)

        x = x + gate1.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift1, scale1), rel_pos_rbf)

        if self.use_cross_attn:

            if context is None:

                raise ValueError('Cross-attention block requires pocket context tokens.')

            shift_cross, scale_cross, gate_cross = self.cross_modulation(cond_emb).chunk(3, dim=-1)

            q = modulate(self.norm_cross_q(x), shift_cross, scale_cross)

            kv = self.norm_cross_kv(context)

            x = x + gate_cross.unsqueeze(1) * self.cross_attn(q, kv, rel_pos_rbf)

        x = x + gate2.unsqueeze(1) * self.ffn(modulate(self.norm2(x), shift2, scale2))

        return x





class DiffusionDiTZero(nn.Module):

    



    def __init__(

        self,

        latent_channels=32,

        pocket_channels=192,

        dim=768,

        depth=12,

        heads=12,

        timesteps=1000,

        dropout=0.0,

        time_emb_dim=128,

        pocket_emb_dim=512,

        cond_emb_dim=256,

        cross_attn_layers=4,

        use_global_pocket_adaln=True,

        use_relative_distance_bias=True,

        rel_pos_num_rbf=32,

        rel_pos_max_dist=9.0,

    ):

        super().__init__()

        self.latent_channels = latent_channels

        self.pocket_channels = pocket_channels

        self.dim = dim

        self.timesteps = timesteps

        self.time_emb_dim = time_emb_dim

        self.pocket_emb_dim = pocket_emb_dim

        self.cond_emb_dim = cond_emb_dim

        self.cross_attn_layers = max(0, int(cross_attn_layers))

        self.use_global_pocket_adaln = use_global_pocket_adaln

        self.use_relative_distance_bias = use_relative_distance_bias

        self.rel_pos_num_rbf = int(rel_pos_num_rbf)

        self.rel_pos_max_dist = float(rel_pos_max_dist)



        self.latent_token_norm = nn.LayerNorm(latent_channels)

        self.pocket_token_norm = nn.LayerNorm(pocket_channels)

        self.input_proj = nn.Linear(latent_channels + pocket_channels, dim)

        self.input_norm = nn.LayerNorm(dim)

        self.pocket_context_proj = nn.Linear(pocket_channels, dim)

        self.pocket_context_norm = nn.LayerNorm(dim)

        self.pos_embed = Fixed3DSinusoidalPE(resolution=6, dim=dim)

        self.time_embed = TimestepEmbedding(time_emb_dim)

        self.time_proj = nn.Sequential(

            nn.Linear(time_emb_dim, cond_emb_dim),

            nn.SiLU(),

            nn.Linear(cond_emb_dim, cond_emb_dim),

        )

        if use_global_pocket_adaln:

            self.pocket_global_proj = nn.Sequential(

                nn.LayerNorm(pocket_channels),

                nn.Linear(pocket_channels, pocket_emb_dim),

                nn.SiLU(),

                nn.Linear(pocket_emb_dim, cond_emb_dim),

            )

            self.cond_fusion = nn.Sequential(

                nn.LayerNorm(cond_emb_dim * 2),

                nn.Linear(cond_emb_dim * 2, cond_emb_dim),

                nn.SiLU(),

                nn.Linear(cond_emb_dim, cond_emb_dim),

            )

        else:

            self.pocket_global_proj = None

            self.cond_fusion = None

        if use_relative_distance_bias:

            self.register_buffer(

                'rel_pos_rbf',

                self._build_relative_rbf(

                    resolution=6,

                    num_rbf=self.rel_pos_num_rbf,

                    max_dist=self.rel_pos_max_dist,

                ),

                persistent=False,

            )

        else:

            self.rel_pos_rbf = None

        cross_start = max(depth - self.cross_attn_layers, depth) if self.cross_attn_layers <= 0 else max(depth - self.cross_attn_layers, 0)

        self.blocks = nn.ModuleList([

            AdaLNZeroBlock(

                dim=dim,

                cond_dim=cond_emb_dim,

                heads=heads,

                dropout=dropout,

                use_cross_attn=(idx >= cross_start),

                rel_pos_num_rbf=self.rel_pos_num_rbf if use_relative_distance_bias else None,

            )

            for idx in range(depth)

        ])

        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)

        self.final_modulation = nn.Sequential(

            nn.SiLU(),

            nn.Linear(cond_emb_dim, 2 * dim),

        )

        self.out_proj = nn.Linear(dim, latent_channels)

        nn.init.zeros_(self.final_modulation[-1].weight)

        nn.init.zeros_(self.final_modulation[-1].bias)

        nn.init.zeros_(self.out_proj.weight)

        nn.init.zeros_(self.out_proj.bias)



    @staticmethod

    def _build_relative_rbf(resolution, num_rbf, max_dist):

        coords_1d = torch.arange(resolution, dtype=torch.float32)

        coords = torch.stack(

            torch.meshgrid(coords_1d, coords_1d, coords_1d, indexing='ij'),

            dim=-1,

        ).reshape(-1, 3)

        dist = torch.cdist(coords, coords, p=2.0)

        centers = torch.linspace(0.0, float(max_dist), int(num_rbf), dtype=torch.float32)

        spacing = float(max_dist) / max(int(num_rbf) - 1, 1)

        sigma = max(spacing * 1.5, 1e-6)

        return torch.exp(-((dist.unsqueeze(-1) - centers) ** 2) / (sigma ** 2))



    def forward(self, x_t, t, pocket_feat):

        return self.forward_with_features(x_t, t, pocket_feat)['pred']



    def forward_with_features(self, x_t, t, pocket_feat):

        bsz, channels = x_t.shape[:2]

        x_flat = x_t.flatten(2).permute(0, 2, 1)

        x_flat = self.latent_token_norm(x_flat)

        pocket_flat = pocket_feat.flatten(2).permute(0, 2, 1)

        pocket_flat = self.pocket_token_norm(pocket_flat)

        x = self.input_norm(self.input_proj(torch.cat([x_flat, pocket_flat], dim=-1)))

        pocket_context = self.pocket_context_norm(self.pocket_context_proj(pocket_flat))



        if t.dtype in (torch.int32, torch.int64, torch.long):

            t = t.float() / float(self.timesteps)

        time_cond = self.time_proj(self.time_embed(t))

        cond_emb = time_cond

        if self.pocket_global_proj is not None:

            pocket_global = pocket_feat.flatten(2).mean(dim=2)

            pocket_cond = self.pocket_global_proj(pocket_global)

            cond_emb = self.cond_fusion(torch.cat([time_cond, pocket_cond], dim=-1))



        x = self.pos_embed(x)

        pocket_context = self.pos_embed(pocket_context)

        rel_pos_rbf = self.rel_pos_rbf

        middle_index = len(self.blocks) // 2

        middle_feat = None

        for block in self.blocks:

            x = block(x, cond_emb, pocket_context, rel_pos_rbf)

            if middle_feat is None and len(self.blocks) > 0 and block is self.blocks[middle_index]:

                middle_feat = x



        shift, scale = self.final_modulation(cond_emb).chunk(2, dim=-1)

        x = modulate(self.final_norm(x), shift, scale)

        out = self.out_proj(x)

        pred = out.permute(0, 2, 1).view(bsz, channels, 6, 6, 6)

        return {

            'pred': pred,

            'middle_feat': middle_feat,

        }



    def forward_with_cfg(self, x_t, t, pocket_feat, cfg_scale=3.0):

        x_cond = self.forward(x_t, t, pocket_feat)

        if cfg_scale == 1.0:

            return x_cond

        x_uncond = self.forward(x_t, t, torch.zeros_like(pocket_feat))

        return x_uncond + cfg_scale * (x_cond - x_uncond)

