import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def plot_training_history(history, title='', save_path=None):
    """Визуализирует кривые обучения одной модели."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history['train_losses'], label='Train Loss')
    ax1.plot(history['test_losses'], label='Test Loss')
    ax1.set_title(f'Loss {title}')
    ax1.set_xlabel('Epoch')
    ax1.legend()

    ax2.plot(history['train_accs'], label='Train Acc')
    ax2.plot(history['test_accs'], label='Test Acc')
    ax2.set_title(f'Accuracy {title}')
    ax2.set_xlabel('Epoch')
    ax2.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)


def plot_comparison(results_dict, save_path=None):
    """
    Сравнивает test accuracy и test loss нескольких моделей на одном графике.
    results_dict: {'название модели': history}
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    for name, history in results_dict.items():
        ax1.plot(history['test_accs'], label=name, marker='o')
        ax2.plot(history['test_losses'], label=name, marker='o')

    ax1.set_title('Test Accuracy Comparison')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    ax1.grid(True)

    ax2.set_title('Test Loss Comparison')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)


def plot_params_and_time(results_dict, save_path=None):
    """Столбчатая диаграмма: количество параметров и время обучения по моделям."""
    names = list(results_dict.keys())
    params = [results_dict[n]['num_params'] for n in names]
    times = [results_dict[n]['train_time'] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(names, params, color='steelblue')
    ax1.set_title('Number of parameters')
    ax1.tick_params(axis='x', rotation=20)

    ax2.bar(names, times, color='indianred')
    ax2.set_title('Training time, sec')
    ax2.tick_params(axis='x', rotation=20)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, class_names=None, title='', save_path=None):
    """Строит confusion matrix по истинным и предсказанным меткам."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im, ax=ax)

    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix {title}')

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                     color='white' if cm[i, j] > cm.max() / 2 else 'black')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)


def plot_feature_maps(model, layer, image, title='', save_path=None, max_maps=8, device='cpu'):
    """
    Прогоняет одну картинку через модель и рисует карты активаций (feature maps)
    указанного слоя (например model.conv1) через forward hook.
    image: тензор (C, H, W), без батч-размерности.
    """
    activation = {}

    def hook(module, inp, out):
        activation['out'] = out.detach()

    handle = layer.register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        model(image.unsqueeze(0).to(device))
    handle.remove()

    fmap = activation['out'][0].cpu()  # (C, H, W)
    n = min(max_maps, fmap.shape[0])

    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.2))
    if n == 1:
        axes = [axes]
    for i in range(n):
        axes[i].imshow(fmap[i], cmap='viridis')
        axes[i].set_xticks([])
        axes[i].set_yticks([])
        axes[i].set_title(f'ch {i}', fontsize=8)

    fig.suptitle(f'Feature maps {title}')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)


def plot_gradient_flow(layer_names, avg_grads, title='', save_path=None):
    """Строит график среднего модуля градиента по слоям (для анализа gradient flow)."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(avg_grads, marker='o')
    ax.set_xticks(range(len(layer_names)))
    ax.set_xticklabels(layer_names, rotation=90)
    ax.set_ylabel('Average gradient magnitude')
    ax.set_title(f'Gradient flow {title}')
    ax.grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close(fig)