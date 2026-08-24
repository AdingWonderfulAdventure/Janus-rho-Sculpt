



import torch

import torch.nn as nn

import torch.nn.functional as F





def compute_data_driven_weight(

    target: torch.Tensor,

    W_base: float = 1.0,

    W_fg_min: float = 10.0,

    alpha: float = 30.0

) -> torch.Tensor:

    

    weight = W_base + alpha * target

    foreground_mask = target > 0

    weight[foreground_mask] = torch.clamp(weight[foreground_mask], min=W_fg_min)

    return weight





class SobelGradient3D(nn.Module):

    



    def __init__(self):

        super().__init__()



        

        sobel_kernels = self._create_sobel_kernels()

        self.register_buffer('sobel_kernels', sobel_kernels)



    def _create_sobel_kernels(self):

        

        

        sobel_x = torch.tensor([

            

            [[-1, -2, -1],

             [-2, -4, -2],

             [-1, -2, -1]],

            

            [[ 0,  0,  0],

             [ 0,  0,  0],

             [ 0,  0,  0]],

            

            [[ 1,  2,  1],

             [ 2,  4,  2],

             [ 1,  2,  1]]

        ], dtype=torch.float32)



        

        

        sobel_x = sobel_x / 16.0



        

        sobel_y = sobel_x.permute(1, 0, 2)



        

        sobel_z = sobel_x.permute(2, 1, 0)



        

        kernels = torch.stack([sobel_x, sobel_y, sobel_z], dim=0)

        kernels = kernels.unsqueeze(1)  



        return kernels



    def forward(self, volume):

        

        

        padded = F.pad(volume, (1, 1, 1, 1, 1, 1), mode='replicate')



        

        gradient = F.conv3d(padded, self.sobel_kernels, padding=0)



        return gradient





def gradient_mse_loss(

    pred: torch.Tensor,

    target: torch.Tensor,

    sobel_module: SobelGradient3D,

    W_base: float = 1.0,

    W_fg_min: float = 10.0,

    alpha: float = 30.0,

    eps: float = 1e-6,

    mask_background: bool = True,

    valid_mask: torch.Tensor = None,

) -> dict:

    

    B = pred.size(0)



    

    grad_pred = sobel_module(pred)      

    grad_target = sobel_module(target)  



    

    grad_diff_sq = (grad_pred - grad_target).pow(2)  



    

    grad_diff_sq_sum = grad_diff_sq.sum(dim=1, keepdim=True)  



    if valid_mask is not None:

        valid_mask = valid_mask.to(device=target.device, dtype=target.dtype).clamp(0, 1)



    if mask_background:

        

        fg_mask = (target > 0.01).float()  

        if valid_mask is not None:

            fg_mask = fg_mask * valid_mask



        

        fg_weight = torch.clamp(1.0 + alpha * target, min=W_fg_min)

        weight = fg_mask * fg_weight  



        

        loss_weighted = (grad_diff_sq_sum * weight).sum()

        fg_count = fg_mask.sum().clamp(min=eps)

        loss_grad = loss_weighted / fg_count

    else:

        

        weight = compute_data_driven_weight(target, W_base, W_fg_min, alpha)

        if valid_mask is not None:

            weight = weight * valid_mask

        loss_weighted = grad_diff_sq_sum * weight

        loss_grad = loss_weighted.view(B, -1).sum(dim=1).mean()



    

    with torch.no_grad():

        grad_mag_pred = grad_pred.pow(2).sum(dim=1).sqrt().mean()

        grad_mag_tgt = grad_target.pow(2).sum(dim=1).sqrt().mean()

        if valid_mask is not None:

            denom = valid_mask.sum().clamp(min=eps)

            grad_mag_pred = (grad_pred.pow(2).sum(dim=1, keepdim=True).sqrt() * valid_mask).sum() / denom

            grad_mag_tgt = (grad_target.pow(2).sum(dim=1, keepdim=True).sqrt() * valid_mask).sum() / denom

        grad_ratio = grad_mag_pred / (grad_mag_tgt + eps)



    return {

        'loss_grad': loss_grad,

        'grad_mag_pred': grad_mag_pred,

        'grad_mag_target': grad_mag_tgt,

        'grad_ratio': grad_ratio

    }

