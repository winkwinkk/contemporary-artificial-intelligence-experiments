"""创建已配置的模型，同时保留兼容 E0/E1 的旧配置。"""
from .cnn import BaselineCNN
from .residual_cnn import ResidualCNN


def create_model(config):
    name = config.get('model', 'baseline')
    if name == 'baseline':
        if config.get('se_stages', []):
            raise ValueError('SE placement requires the residual model')
        return BaselineCNN(config['channels'], config['dropout'])
    if name == 'residual':
        return ResidualCNN(config['channels'], config['dropout'],
                           se_stages=config.get('se_stages', []),
                           se_reduction=config.get('se_reduction', 16), seed=config['seed'])
    raise ValueError(f'Unknown model: {name}')
