import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomConv2d(nn.Module):
    """
    Кастомный сверточный слой: обычная Conv2d + обучаемый канальный масштаб (gamma).
    Дополнительная логика - после свертки каждый канал домножается на свой
    обучаемый коэффициент, это позволяет сети регулировать вклад каждого канала.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.gamma = nn.Parameter(torch.ones(1, out_channels, 1, 1))

    def forward(self, x):
        out = self.conv(x)
        return out * self.gamma


class ChannelAttention(nn.Module):
    """
    Простой attention механизм для CNN (аналог Squeeze-and-Excitation).
    Сжимаем карту признаков в вектор (global avg pool), пропускаем через
    маленькую FC сеть, получаем веса каналов от 0 до 1 и умножаем на них
    исходные карты признаков.
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, reduced)
        self.fc2 = nn.Linear(reduced, channels)

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        y = y.view(b, c, 1, 1)
        return x * y


class CustomActivationFunction(torch.autograd.Function):
    """
    Кастомная функция активации (аналог ELU), реализованная вручную
    через torch.autograd.Function - с явным forward и backward проходом.
    f(x) = x,               если x > 0
    f(x) = alpha*(exp(x)-1), если x <= 0
    """

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return torch.where(x > 0, x, alpha * (torch.exp(x) - 1))

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        alpha = ctx.alpha
        grad_input = torch.where(x > 0, torch.ones_like(x), alpha * torch.exp(x))
        return grad_output * grad_input, None


class CustomActivation(nn.Module):
    """Обертка над CustomActivationFunction, чтобы использовать как обычный слой."""

    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return CustomActivationFunction.apply(x, self.alpha)


class CustomPool2d(nn.Module):
    """
    Кастомный pooling слой: смесь max и average pooling с обучаемым
    коэффициентом alpha (через sigmoid, чтобы был в диапазоне 0..1).
    output = alpha * maxpool(x) + (1 - alpha) * avgpool(x)
    """

    def __init__(self, kernel_size=2, stride=2):
        super().__init__()
        self.maxpool = nn.MaxPool2d(kernel_size, stride)
        self.avgpool = nn.AvgPool2d(kernel_size, stride)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        alpha = torch.sigmoid(self.alpha_raw)
        return alpha * self.maxpool(x) + (1 - alpha) * self.avgpool(x)


class BasicResidualBlock(nn.Module):
    """Базовый Residual блок (2 conv 3x3), как в оригинальном ResNet-18/34."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class BottleneckResidualBlock(nn.Module):
    """
    Bottleneck Residual блок (1x1 -> 3x3 -> 1x1), как в ResNet-50+.
    1x1 свертки сначала уменьшают число каналов в 4 раза (экономия параметров
    и вычислений), а затем 3x3 свертка работает с уменьшенной размерностью.
    """

    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        bottleneck_channels = out_channels // self.expansion

        self.conv1 = nn.Conv2d(in_channels, bottleneck_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)
        self.conv2 = nn.Conv2d(bottleneck_channels, bottleneck_channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)
        self.conv3 = nn.Conv2d(bottleneck_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class WideResidualBlock(nn.Module):
    """
    Wide Residual блок (в стиле Wide ResNet) - pre-activation (BN-ReLU-Conv)
    + Dropout между свертками. "Wide" - имеется в виду, что в сети, которая
    строится из этих блоков, используется намного больше каналов, чем
    в базовом варианте.
    """

    def __init__(self, in_channels, out_channels, stride=1, dropout_p=0.3):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.dropout = nn.Dropout2d(dropout_p)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        out = self.conv1(out)
        out = self.dropout(out)
        out = F.relu(self.bn2(out))
        out = self.conv2(out)
        out += self.shortcut(x)
        return out


class BasicResNetMNIST(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(16)
        self.block1 = BasicResidualBlock(16, 16)
        self.block2 = BasicResidualBlock(16, 32, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(32 * 4 * 4, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class BottleneckResNetMNIST(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(16)
        self.block1 = BottleneckResidualBlock(16, 32)
        self.block2 = BottleneckResidualBlock(32, 64, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(64 * 4 * 4, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class WideResNetMNIST(nn.Module):
    def __init__(self, num_classes=10, widen_factor=4):
        super().__init__()
        base = 16
        self.conv1 = nn.Conv2d(1, base, 3, 1, 1)
        self.block1 = WideResidualBlock(base, base * widen_factor)
        self.block2 = WideResidualBlock(base * widen_factor, base * widen_factor * 2, stride=2)
        self.bn_final = nn.BatchNorm2d(base * widen_factor * 2)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(base * widen_factor * 2 * 4 * 4, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.block1(x)
        x = self.block2(x)
        x = F.relu(self.bn_final(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
