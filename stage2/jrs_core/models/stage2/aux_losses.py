



import torch





def aux_loss_weighted_l1(recon, target, fg_weight=10.0, threshold=0.1):

    

    weight_mask = torch.where(target > threshold, fg_weight, 1.0)

    return (torch.abs(recon - target) * weight_mask).mean()

