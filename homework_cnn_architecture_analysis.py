import logging

import torch
import torch.nn as nn

from datasets import get_mnist_loaders
from models.cnn_models import (CNNKernelCombo, CNNKernelVariant,
                               CNNWithResidual, DeepCNN, MediumCNN, ShallowCNN)
from utils.comparison_utils import (get_gradient_flow, run_comparison,
                                    save_results)
from utils.visualization_utils import (plot_comparison, plot_feature_maps,
                                       plot_gradient_flow,
                                       plot_params_and_time,
                                       plot_training_history)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def receptive_field_2layers(kernel_size):
    """
    Рецептивное поле для стека из 2 conv слоев с одинаковым ядром, stride=1.
    Формула: RF = 1 + число_слоев * (kernel_size - 1)
    """
    return 1 + 2 * (kernel_size - 1)


def kernel_size_analysis(device, epochs, lr):
    logger.info('Задание 2.1: влияние размера ядра свертки')
    train_loader, test_loader = get_mnist_loaders(batch_size=64)

    models = {
        '3x3': CNNKernelVariant(kernel_size=3),
        '5x5': CNNKernelVariant(kernel_size=5),
        '7x7': CNNKernelVariant(kernel_size=7),
        '1x1+3x3': CNNKernelCombo(),
    }

    # рецептивное поле считаем только для одиночных ядер (для комбо оно другое,
    # там 1x1 не увеличивает RF, а два 3x3 дают RF = 1 + 2*(3-1) = 5)
    for name in ['3x3', '5x5', '7x7']:
        k = int(name.split('x')[0])
        rf = receptive_field_2layers(k)
        logger.info(f'{name}: receptive field = {rf}x{rf}')
    logger.info('1x1+3x3: receptive field = 5x5 (1x1 не увеличивает RF)')

    results = run_comparison(models, train_loader, test_loader, epochs=epochs, lr=lr, device=device)

    for name, history in results.items():
        plot_training_history(history, title=f'kernel {name}',
                               save_path=f'plots/kernel_{name.replace("x", "_")}_history.png')

    plot_comparison(results, save_path='plots/kernel_size_comparison.png')
    plot_params_and_time(results, save_path='plots/kernel_size_params_time.png')
    save_results(results, "results/architecture_analysis/kernel_size")

    # визуализация активаций первого слоя на одной тестовой картинке
    image, _ = test_loader.dataset[0]
    for name, model in models.items():
        layer = model.conv1 if hasattr(model, 'conv1') else model.conv1x1
        plot_feature_maps(model, layer, image, title=f'kernel {name}',
                           save_path=f'plots/kernel_{name.replace("x", "_")}_activations.png',
                           device=device)

    return results


def depth_analysis(device, epochs, lr):
    logger.info('Задание 2.2: влияние глубины CNN')
    train_loader, test_loader = get_mnist_loaders(batch_size=64)

    models = {
        'Shallow (2 conv)': ShallowCNN(),
        'Medium (4 conv)': MediumCNN(),
        'Deep (6 conv)': DeepCNN(),
        'CNN + Residual': CNNWithResidual(),
    }

    results = run_comparison(models, train_loader, test_loader, epochs=epochs, lr=lr, device=device)

    for name, history in results.items():
        plot_training_history(history, title=name,
                               save_path=f'plots/depth_{name.replace(" ", "_").replace("(", "").replace(")", "")}_history.png')

    plot_comparison(results, save_path='plots/depth_comparison.png')
    plot_params_and_time(results, save_path='plots/depth_params_time.png')
    save_results(results, "results/architecture_analysis/depth")

    # gradient flow: сравниваем затухание градиентов в глубокой сети без/с residual
    logger.info('Анализ gradient flow (vanishing gradients)')
    criterion = nn.CrossEntropyLoss()
    for name in ['Shallow (2 conv)', 'Deep (6 conv)', 'CNN + Residual']:
        layer_names, avg_grads = get_gradient_flow(models[name], train_loader, criterion, device=device)
        clean_name = name.replace(" ", "_").replace("(", "").replace(")", "")
        plot_gradient_flow(layer_names, avg_grads, title=name,
                            save_path=f'plots/depth_gradflow_{clean_name}.png')
        logger.info(f'{name}: средний градиент по слоям = {[round(g, 6) for g in avg_grads]}')

    # feature maps последнего conv слоя: неглубокая сеть vs глубокая
    image, _ = test_loader.dataset[0]
    plot_feature_maps(models['Shallow (2 conv)'], models['Shallow (2 conv)'].conv2, image,
                       title='Shallow, conv2', save_path='plots/depth_shallow_last_conv.png',
                       device=device)
    plot_feature_maps(models['Deep (6 conv)'], models['Deep (6 conv)'].conv6, image,
                       title='Deep, conv6', save_path='plots/depth_deep_last_conv.png',
                       device=device)

    return results


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Используется устройство: {device}')
    if device.type == 'cpu':
        logger.warning('CUDA недоступна, обучение идет на CPU.')

    EPOCHS = 5
    LR = 0.001

    kernel_results = kernel_size_analysis(device, EPOCHS, LR)
    depth_results = depth_analysis(device, EPOCHS, LR)
    logger.info('Готово. Графики сохранены в папку plots/')
