"""学习率调度以及明确的、回溯式早停模拟。"""
import math

from torch.optim.lr_scheduler import CosineAnnealingLR


def create_scheduler(optimizer, config):
    name = config.get('scheduler', 'none')
    if name == 'none':
        return None
    if name == 'cosine':
        t_max = config.get('cosine_t_max', 50)
        eta_min = config.get('cosine_eta_min', 0.001)
        if not isinstance(t_max, int) or t_max < 1 or not 0 <= eta_min <= config['learning_rate']:
            raise ValueError('无效的余弦时间范围或最小学习率')
        return CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)
    raise ValueError(f'不支持的调度器: {name}')


def replay_early_stopping(history, patience=8, min_delta=0.0):
    """模拟验证损失监控；在已观测的前缀中选择验证准确率最高的轮次。

    基于历史前缀中验证损失连续未改善的轮数触发，并记录该轮次之前的最佳验证准确率。
    """
    if not history or patience < 1 or min_delta < 0:
        raise ValueError('需要非空历史、正的耐心值和非负的增量')
    best_loss, loss_epoch, bad = math.inf, None, 0
    stop_index = len(history)-1
    triggered = False
    for i, row in enumerate(history):
        loss = float(row['val_loss'])
        if not math.isfinite(loss):
            raise ValueError('无法回放非有限的验证损失')
        if loss < best_loss-min_delta:
            best_loss, loss_epoch, bad = loss, int(row['epoch']), 0
        else:
            bad += 1
        if bad >= patience:
            stop_index, triggered = i, True
            break
    prefix = history[:stop_index+1]
    key = lambda row: (float(row['val_accuracy']), -float(row['val_loss']))
    best_prefix, best_full = max(prefix, key=key), max(history, key=key)
    times = [float(row['epoch_time']) for row in history]
    import statistics
    median_time = statistics.median(times)
    return dict(
        record_type='log_replay_simulation', monitor='val_loss', patience=patience,
        min_delta=min_delta, triggered=triggered, simulated_stop_epoch=int(prefix[-1]['epoch']),
        monitored_best_loss=best_loss, monitored_best_loss_epoch=loss_epoch,
        prefix_best_accuracy_epoch=int(best_prefix['epoch']),
        prefix_best_val_accuracy=float(best_prefix['val_accuracy']),
        full_best_accuracy_epoch=int(best_full['epoch']),
        full_best_val_accuracy=float(best_full['val_accuracy']),
        accuracy_loss_vs_full_pp=100*(float(best_full['val_accuracy'])-float(best_prefix['val_accuracy'])),
        completed_epochs=len(history), simulated_saved_epochs=len(history)-len(prefix),
        simulated_saved_epoch_fraction=(len(history)-len(prefix))/len(history),
        estimated_prefix_elapsed_seconds=sum(times[:stop_index+1]),
        estimated_avoided_elapsed_seconds=sum(times[stop_index+1:]),
        anomalous_elapsed_epochs=[int(row['epoch']) for row, seconds in zip(history, times)
                                  if seconds > 2*median_time],
        actual_training_saved=False, checkpoint_exported=False, test_evaluated=False,
        note='仅为回溯模拟；经过时间的估计包括已记录的等待/异常。'
             '没有从指标中重建前缀检查点。')
