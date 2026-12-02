"""按样本数加权计算轮次指标，并设置确定性随机种子。"""
import random
import time

import numpy as np
import torch


def seed_everything(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def run_epoch(model, loader, criterion, device, optimizer=None, log_every=0):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    targets, predictions, confidences = [], [], []
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch, (images, labels) in enumerate(loader, 1):
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError('非有限损失；在恢复之前请检查配置')
            if training:
                loss.backward()
                optimizer.step()
            predicted = logits.argmax(dim=1)
            count += labels.numel()
            loss_sum += loss.item() * labels.numel()
            correct += (predicted == labels).sum().item()
            if not training:
                targets.extend(labels.cpu().tolist())
                predictions.extend(predicted.cpu().tolist())
                confidences.extend(logits.softmax(dim=1).amax(dim=1).cpu().tolist())
            if log_every and batch % log_every == 0:
                print(f'  batch {batch}/{len(loader)} loss={loss_sum/count:.4f} '
                      f'acc={correct/count:.4f} elapsed={time.perf_counter()-started:.1f}s', flush=True)
    return {'loss': loss_sum / count, 'accuracy': correct / count,
            'seconds': time.perf_counter() - started, 'targets': targets,
            'predictions': predictions, 'confidences': confidences}
