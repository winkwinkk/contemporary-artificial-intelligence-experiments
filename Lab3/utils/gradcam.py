"""使用前向激活和 autograd.grad 实现 Grad-CAM，不更新模型权重。"""
import torch
from torch.nn import functional as F


def grad_cam(model, layer, image, target_class):
    """返回归一化到输入图像尺寸的 CAM，以及单张评估图像的 logits。

    对完整的阶段输出设置钩子；这样可避免与网络内部就地 ReLU 的反向钩子交互，不会累积参数梯度。
    """
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError('Grad-CAM 需要一个 NCHW 图像')
    if any(module.training for module in model.modules()):
        raise ValueError('Grad-CAM 需要评估模式以保持 BatchNorm 状态')
    captured = []
    handle = layer.register_forward_hook(lambda module, args, output: captured.append(output))
    try:
        with torch.enable_grad():
            source = image.detach().clone().requires_grad_(True)
            logits = model(source)
            if len(captured) != 1 or not 0 <= target_class < logits.shape[1]:
                raise ValueError('无效的目标层调用或目标类')
            activation = captured[0]
            gradient, = torch.autograd.grad(logits[0, target_class], activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights*activation).sum(dim=1, keepdim=True).relu()
            native_size = list(cam.shape[-2:])
            cam = F.interpolate(cam, size=image.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
            cam = cam-cam.min()
            peak = cam.max()
            cam = cam/peak if peak > 0 else torch.zeros_like(cam)
            if not torch.isfinite(cam).all() or not torch.isfinite(logits).all():
                raise FloatingPointError('非有限的 Grad-CAM 输出')
            return cam.detach().cpu().numpy(), logits.detach().cpu(), native_size
    finally:
        handle.remove()
