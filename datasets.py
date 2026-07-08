import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, Subset, TensorDataset
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


class MNISTDataset(Dataset):
    def __init__(self, train=True, transform=None):
        super().__init__()
        self.dataset = torchvision.datasets.MNIST(
            root='./data',
            train=train,
            download=True,
            transform=transform
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


class CIFARDataset(Dataset):
    def __init__(self, train=True, transform=None):
        super().__init__()
        self.dataset = torchvision.datasets.CIFAR10(
            root='./data',
            train=train,
            download=True,
            transform=transform
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def get_mnist_loaders(batch_size=64, num_workers=2):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = MNISTDataset(train=True, transform=transform)
    test_dataset = MNISTDataset(train=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True,
                               persistent_workers=(num_workers > 0))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))

    return train_loader, test_loader


def get_cifar_loaders(batch_size=64, num_workers=2, train_size=None, test_size=None):
    """
    train_size / test_size: если задать число, вместо полного датасета
    будет использована случайная подвыборка такого размера (для ускорения на CPU).
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])

    train_dataset = CIFARDataset(train=True, transform=transform)
    test_dataset = CIFARDataset(train=False, transform=transform)

    if train_size is not None:
        train_dataset = Subset(train_dataset, torch.randperm(len(train_dataset))[:train_size])
    if test_size is not None:
        test_dataset = Subset(test_dataset, torch.randperm(len(test_dataset))[:test_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True,
                               persistent_workers=(num_workers > 0))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              persistent_workers=(num_workers > 0))

    return train_loader, test_loader


def get_digits_loaders(batch_size=64, test_frac=0.2, random_state=42):
    """
    Датасет sklearn.datasets.load_digits: рукописные цифры 8x8, 10 классов, ~1800 картинок.
    Используется вместо CIFAR-10, так как встроен в scikit-learn и не требует интернета.
    """
    digits = load_digits()
    X = digits.images.astype(np.float32) / 16.0  # исходные пиксели 0..16, нормируем в 0..1
    y = digits.target.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_frac, random_state=random_state, stratify=y
    )

    X_train = torch.from_numpy(X_train).unsqueeze(1)  # (N, 1, 8, 8)
    X_test = torch.from_numpy(X_test).unsqueeze(1)
    y_train = torch.from_numpy(y_train)
    y_test = torch.from_numpy(y_test)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader