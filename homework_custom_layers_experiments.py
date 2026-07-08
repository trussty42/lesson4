import logging

import torch
import torch.nn as nn

from datasets import get_mnist_loaders
from models.custom_layers import (BasicResNetMNIST, BottleneckResNetMNIST,
                                  ChannelAttention, CustomActivation,
                                  CustomConv2d, CustomPool2d, WideResNetMNIST)
from utils.comparison_utils import (count_parameters, get_gradient_flow,
                                    run_comparison, save_results)
from utils.visualization_utils import (plot_comparison, plot_gradient_flow,
                                       plot_params_and_time,
                                       plot_training_history)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def test_custom_layers():
    """
    Задание 3.1: проверка кастомных слоев на простых примерах
    и сравнение со стандартными аналогами из PyTorch.
    """
    logger.info('Задание 3.1: тестирование кастомных слоев')
    x = torch.randn(4, 3, 16, 16)

    # 1. Кастомный сверточный слой
    custom_conv = CustomConv2d(3, 8, kernel_size=3, stride=1, padding=1)
    standard_conv = nn.Conv2d(3, 8, 3, 1, 1)
    out_custom = custom_conv(x)
    out_standard = standard_conv(x)
    logger.info(f'CustomConv2d: выход {tuple(out_custom.shape)}, '
                f'nn.Conv2d: выход {tuple(out_standard.shape)}')
    assert out_custom.shape == out_standard.shape, 'форма выхода CustomConv2d не совпадает с Conv2d'

    # 2. Attention механизм
    attention = ChannelAttention(channels=8, reduction=4)
    feature_map = torch.randn(4, 8, 10, 10)
    out_attention = attention(feature_map)
    logger.info(f'ChannelAttention: вход {tuple(feature_map.shape)}, выход {tuple(out_attention.shape)}')
    assert out_attention.shape == feature_map.shape, 'attention не должен менять форму тензора'

    # 3. Кастомная функция активации (сравниваем с nn.ELU)
    custom_act = CustomActivation(alpha=1.0)
    standard_act = nn.ELU(alpha=1.0)
    test_values = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    test_values_std = test_values.detach().clone().requires_grad_(True)

    out_custom_act = custom_act(test_values)
    out_std_act = standard_act(test_values_std)
    logger.info(f'CustomActivation(x)  = {out_custom_act.tolist()}')
    logger.info(f'nn.ELU(x)            = {out_std_act.tolist()}')
    assert torch.allclose(out_custom_act, out_std_act, atol=1e-5), \
        'CustomActivation должна давать те же значения, что и nn.ELU'

    # проверяем backward
    out_custom_act.sum().backward()
    out_std_act.sum().backward()
    logger.info(f'grad CustomActivation = {test_values.grad.tolist()}')
    logger.info(f'grad nn.ELU           = {test_values_std.grad.tolist()}')
    assert torch.allclose(test_values.grad, test_values_std.grad, atol=1e-5), \
        'градиенты CustomActivation должны совпадать с nn.ELU'

    # 4. Кастомный pooling слой
    custom_pool = CustomPool2d(kernel_size=2, stride=2)
    maxpool = nn.MaxPool2d(2, 2)
    avgpool = nn.AvgPool2d(2, 2)
    pool_input = torch.randn(4, 8, 10, 10)
    out_custom_pool = custom_pool(pool_input)
    logger.info(f'CustomPool2d: выход {tuple(out_custom_pool.shape)}, '
                f'MaxPool2d: {tuple(maxpool(pool_input).shape)}, '
                f'AvgPool2d: {tuple(avgpool(pool_input).shape)}')
    assert out_custom_pool.shape == maxpool(pool_input).shape, \
        'CustomPool2d должен давать ту же форму выхода, что и MaxPool2d'

    logger.info('Все кастомные слои прошли проверку успешно')


def residual_block_experiments(device, epochs, lr):
    """
    Задание 3.2: сравнение Basic / Bottleneck / Wide Residual блоков.
    """
    logger.info('Задание 3.2: сравнение вариантов Residual блоков')
    train_loader, test_loader = get_mnist_loaders(batch_size=64)

    models = {
        'Basic Residual': BasicResNetMNIST(),
        'Bottleneck Residual': BottleneckResNetMNIST(),
        'Wide Residual': WideResNetMNIST(widen_factor=4),
    }

    for name, model in models.items():
        logger.info(f'{name}: параметров = {count_parameters(model)}')

    results = run_comparison(models, train_loader, test_loader, epochs=epochs, lr=lr, device=device)

    for name, history in results.items():
        plot_training_history(history, title=name,
                               save_path=f'plots/resblock_{name.replace(" ", "_")}_history.png')

    plot_comparison(results, save_path='plots/resblock_comparison.png')
    plot_params_and_time(results, save_path='plots/resblock_params_time.png')
    save_results(results, "results/residual_blocks")

    # стабильность обучения: разброс (std) test loss по эпохам - чем меньше, тем стабильнее
    logger.info('Анализ стабильности обучения (std test_loss по эпохам)')
    for name, history in results.items():
        losses = torch.tensor(history['test_losses'])
        logger.info(f'{name}: std(test_loss) = {losses.std().item():.4f}')

    # gradient flow для всех трех вариантов
    criterion = nn.CrossEntropyLoss()
    for name, model in models.items():
        layer_names, avg_grads = get_gradient_flow(model, train_loader, criterion, device=device)
        plot_gradient_flow(layer_names, avg_grads, title=name,
                            save_path=f'plots/resblock_gradflow_{name.replace(" ", "_")}.png')

    return results


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Используется устройство: {device}')
    if device.type == 'cpu':
        logger.warning('CUDA недоступна, обучение идет на CPU.')

    test_custom_layers()

    EPOCHS = 5
    LR = 0.001
    resblock_results = residual_block_experiments(device, EPOCHS, LR)
    logger.info('Готово. Графики сохранены в папку plots/')
