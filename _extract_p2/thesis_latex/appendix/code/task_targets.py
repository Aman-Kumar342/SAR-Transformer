import torch
import torch.nn.functional as F


def _dilate(m: torch.Tensor, k: int) -> torch.Tensor:
    return F.max_pool2d(m, kernel_size=k, stride=1, padding=k // 2)


def _erode(m: torch.Tensor, k: int) -> torch.Tensor:
    return 1.0 - F.max_pool2d(1.0 - m, kernel_size=k, stride=1, padding=k // 2)


def derive_task_target(image: torch.Tensor, mask: torch.Tensor, task: str) -> torch.Tensor:
    """
    image: (B, 1, H, W) preprocessed SAR tensor (log-Yeo-Johnson normalized)
    mask:  (B, H, W) int64 binary mask (0=background, 1=building/road)
    returns: (B, H, W) int64 binary task-specific target
    """
    m = mask.unsqueeze(1).float()

    if task == 'construction':
        target = m
    elif task == 'demolition':
        target = (_dilate(m, 5) - _erode(m, 5)).clamp(0.0, 1.0)
    elif task == 'vegetation':
        B = image.size(0)
        flat = image.view(B, -1)
        thresh = flat.quantile(0.30, dim=1).view(B, 1, 1, 1)
        low_bs = (image < thresh).float()
        target = low_bs * (1.0 - m)
    elif task == 'roads':
        opened = _dilate(_erode(m, 5), 3)
        target = (m - opened).clamp(0.0, 1.0)
    else:
        raise ValueError(f"unknown task: {task}")

    return (target.squeeze(1) > 0.5).long()
