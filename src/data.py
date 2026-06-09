from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

def get_dataloaders(dataset='mnist', batch_size=128, num_workers=2):
    if dataset == 'mnist':
        transform = transforms.ToTensor()
        train_set = datasets.MNIST(root=str(DATA_ROOT), train=True, download=True, transform=transform)
        test_set = datasets.MNIST(root=str(DATA_ROOT), train=False, download=True, transform=transform)

    elif dataset == 'cifar10':
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        test_transform = transforms.ToTensor()
        train_set = datasets.CIFAR10(root=str(DATA_ROOT), train=True, download=True, transform=train_transform)
        test_set = datasets.CIFAR10(root=str(DATA_ROOT), train=False, download=True, transform=test_transform)

    else:
        raise ValueError(f'Unsupported dataset: {dataset}')

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader