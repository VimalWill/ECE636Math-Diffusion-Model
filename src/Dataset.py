# fetch MNIST dataset from torch
from torchvision.datasets.mnist import MNIST
from torchvision import transforms
from torch.utils.data import DataLoader


def get_mnist_dataloader(root: str = "./data", batch_size: int = 64, train: bool = True, num_workers: int = 2) -> DataLoader:
    transform = transforms.Compose([
        transforms.ToTensor(),           # [0, 255] -> [0.0, 1.0]
        transforms.Normalize((0.5,), (0.5,)),  # [0, 1] -> [-1, 1]
    ])

    dataset = MNIST(root=root, train=train, download=True, transform=transform)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        drop_last=True,
    )
