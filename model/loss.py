import torch
import torch.nn as nn
import torch.nn.functional as F

def soft_iou_loss(inputs, targets, smooth=1e-6):
    """L_O"""
    inputs = torch.sigmoid(inputs)
    intersection = (inputs * targets).sum(dim=(1,2,3))
    input_a = torch.sum(inputs, dim=(1, 2, 3))
    target_a = torch.sum(targets, dim=(1, 2, 3))
    # 面积差异
    dis = torch.pow((input_a - target_a) / 2, 2)
    alpha = (torch.min(input_a, target_a) + dis + smooth) / (torch.max(input_a, target_a) + dis + smooth)
    union = input_a + target_a - intersection
    soft_iou = (intersection + smooth) / (union + smooth)
    loss = 1 - (alpha * soft_iou).mean()
    return loss

def centroid_loss(inputs, targets):
    """R_C"""
    inputs = torch.sigmoid(inputs)
    B, _, H, W = inputs.shape
    losses = []
    for b in range(B):
        pred_mask = (inputs[b,0] > 0.5).float()
        gt_mask   = (targets[b,0] > 0.5).float()
        pred_y, pred_x = torch.nonzero(pred_mask, as_tuple=True)
        gt_y, gt_x     = torch.nonzero(gt_mask, as_tuple=True)

        if len(pred_x) > 0 and len(gt_x) > 0:
            cx_pred = pred_x.float().mean() / W
            cy_pred = pred_y.float().mean() / H
            cx_gt   = gt_x.float().mean() / W
            cy_gt   = gt_y.float().mean() / H
            losses.append(((cx_pred - cx_gt)**2 + (cy_pred - cy_gt)**2)**0.5)
        else:
            losses.append(torch.tensor(0.0, device=inputs.device))

    return torch.stack(losses).mean()

def criterion(outputs, targets, w_iou=1.0, w_centroid=0.5):
    """
      total_loss = ( w_iou * IoU + w_centroid * Centroid) / num_outputs
    """
    if not isinstance(outputs, list):
        outputs = [outputs]

    total_loss = 0
    for out in outputs:
        iou = soft_iou_loss(out, targets)
        cen = centroid_loss(out, targets)
        total_loss += w_iou * iou + w_centroid * cen
    total_loss /= len(outputs)
    return total_loss

