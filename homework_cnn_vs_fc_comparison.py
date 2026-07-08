import logging
import torch
import torch.nn as nn

from datasets import get_mnist_loaders, get_digits_loaders
from models.fc_models import FCNetMNIST, FCNetDigits
from models.cnn_models import SimpleCNN, CNNWithResidual, DigitsResCNN, DigitsResCNNReg
from utils.comparison_utils import (
    run_comparison,
    get_predictions,
    get_gradient_flow,
    save_results,
)
from utils.visualization_utils import (
    plot_training_history,
    plot_comparison,
    plot_params_and_time,
    plot_confusion_matrix,
    plot_gradient_flow,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def mnist_comparison(device, epochs, lr):
    logger.info('Задание 1.1: MNIST, FC vs CNN vs CNN+Residual')
    train_loader, test_loader = get_mnist_loaders(batch_size=64)

    models = {
        'FC Network': FCNetMNIST(),
        'Simple CNN': SimpleCNN(input_channels=1, num_classes=10),
        'CNN + Residual': CNNWithResidual(input_channels=1, num_classes=10),
    }

    results = run_comparison(models, train_loader, test_loader, epochs=epochs, lr=lr, device=device)

    for name, history in results.items():
        plot_training_history(history, title=name,
                               save_path=f'plots/mnist_{name.replace(" ", "_")}_history.png')

    plot_comparison(results, save_path='plots/mnist_comparison.png')
    plot_params_and_time(results, save_path='plots/mnist_params_time.png')
    save_results(results, "results/mnist_comparison")
    return results


def digits_comparison(device, epochs, lr):
    """
    Второй датасет для сравнения FC vs CNN+Residual.
    Вместо CIFAR-10 используется sklearn digits (не требует интернета) -
    официальный источник CIFAR-10 был недоступен из-за проблем с сетью у провайдера.
    """
    logger.info('Задание 1.2: sklearn digits, FC vs Residual CNN vs Residual CNN + регуляризация')
    train_loader, test_loader = get_digits_loaders(batch_size=32)

    models = {
        'FC Network': FCNetDigits(),
        'Residual CNN': DigitsResCNN(),
        'Residual CNN + Reg': DigitsResCNNReg(),
    }

    results = run_comparison(models, train_loader, test_loader, epochs=epochs, lr=lr, device=device)

    for name, history in results.items():
        plot_training_history(history, title=name,
                               save_path=f'plots/digits_{name.replace(" ", "_")}_history.png')

    plot_comparison(results, save_path='plots/digits_comparison.png')
    plot_params_and_time(results, save_path='plots/digits_params_time.png')

    # анализ переобучения: разница между train и test accuracy на последней эпохе
    logger.info('Анализ переобучения (train_acc - test_acc на последней эпохе)')
    for name, history in results.items():
        gap = history['train_accs'][-1] - history['test_accs'][-1]
        logger.info(f'{name}: gap = {gap:.4f}')

    # confusion matrix для лучшей модели по test accuracy
    best_name = max(results, key=lambda n: results[n]['test_accs'][-1])
    logger.info(f'Лучшая модель по test accuracy: {best_name}')
    best_model = models[best_name]
    class_names = [str(i) for i in range(10)]
    y_true, y_pred = get_predictions(best_model, test_loader, device=device)
    plot_confusion_matrix(y_true, y_pred, class_names=class_names, title=best_name,
                            save_path='plots/digits_confusion_matrix.png')

    # gradient flow для сети без residual (FC) и с residual, чтобы сравнить
    criterion = nn.CrossEntropyLoss()
    for name in ['FC Network', 'Residual CNN']:
        layer_names, avg_grads = get_gradient_flow(models[name], train_loader, criterion, device=device)
        plot_gradient_flow(layer_names, avg_grads, title=name,
                             save_path=f'plots/digits_gradflow_{name.replace(" ", "_")}.png')
    save_results(results, "results/digits_comparison")
    return results


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Используется устройство: {device}')
    if device.type == 'cpu':
        logger.warning('CUDA недоступна, обучение идет на CPU.')

    MNIST_EPOCHS = 5
    DIGITS_EPOCHS = 15
    LR = 0.001

    mnist_results = mnist_comparison(device, MNIST_EPOCHS, LR)
    digits_results = digits_comparison(device, DIGITS_EPOCHS, LR)
    logger.info('Готово. Графики сохранены в папку plots/')