import os
import csv

import torch
from utils.training_utils import train_model


def count_parameters(model):
    """Подсчитывает количество обучаемых параметров модели."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_comparison(models_dict, train_loader, test_loader, epochs=5, lr=0.001, device='cpu'):
    """
    Обучает несколько моделей с одинаковыми гиперпараметрами и собирает результаты.
    models_dict: словарь вида {'название модели': model}
    """
    results = {}
    for name, model in models_dict.items():
        print(f'\nОбучение: {name}')
        model = model.to(device)
        params = count_parameters(model)
        print(f'Параметров: {params}')

        history = train_model(model, train_loader, test_loader,
                              epochs=epochs, lr=lr, device=device)
        history['num_params'] = params
        results[name] = history

    return results


def get_predictions(model, data_loader, device='cpu'):
    """Прогоняет модель по data_loader и возвращает списки истинных и предсказанных меток."""
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for data, target in data_loader:
            data = data.to(device)
            output = model(data)
            pred = output.argmax(dim=1).cpu()
            all_preds.extend(pred.tolist())
            all_targets.extend(target.tolist())
    return all_targets, all_preds


def get_gradient_flow(model, data_loader, criterion, device='cpu'):
    """
    Делает один forward+backward проход и возвращает средний модуль градиента
    по каждому слою с весами (для анализа vanishing/exploding gradients).
    """
    model.train()
    data, target = next(iter(data_loader))
    data, target = data.to(device), target.to(device)

    model.zero_grad()
    output = model(data)
    loss = criterion(output, target)
    loss.backward()

    layer_names = []
    avg_grads = []
    for name, param in model.named_parameters():
        if param.requires_grad and 'weight' in name and param.grad is not None:
            layer_names.append(name)
            avg_grads.append(param.grad.abs().mean().item())

    return layer_names, avg_grads


def save_results(results, save_dir):
    """
    Сохраняет итоговые результаты экспериментов в CSV.
    """

    os.makedirs(save_dir, exist_ok=True)

    file_path = os.path.join(save_dir, "results.csv")

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Model",
            "Train Accuracy",
            "Test Accuracy",
            "Train Time (s)",
            "Inference Time (s)",
            "Parameters"
        ])

        for model_name, history in results.items():
            writer.writerow([
                model_name,
                round(history["train_accs"][-1], 4),
                round(history["test_accs"][-1], 4),
                round(history["train_time"], 2),
                round(history["inference_time_per_batch"], 5),
                history["num_params"]
            ])

    print(f"Результаты сохранены: {file_path}")
