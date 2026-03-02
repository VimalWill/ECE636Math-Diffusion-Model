import torch
import torch.nn.functional as F
from torch.optim import Adam

from src.Dataset import get_mnist_dataloader
from src.model import DiffusionModel
from src.diffusion import DiffusionSchedule


def train(
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 2e-4,
    T: int = 1000,
    p_uncond: float = 0.15,   # probability of replacing label with null
    schedule: str = "linear",
    device: str = "cpu",
    save_path: str = "checkpoint.pt",
):
    loader = get_mnist_dataloader(batch_size=batch_size)
    model = DiffusionModel().to(device)
    diffusion = DiffusionSchedule(T=T, schedule=schedule, device=device)
    optimizer = Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0.0
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            # CFG: randomly replace labels with null label (index 10)
            mask = torch.rand(labels.shape[0], device=device) < p_uncond
            labels_cfg = labels.masked_fill(mask, 10)

            # Random timestep per sample
            t = torch.randint(0, T, (images.shape[0],), device=device)

            # Forward diffusion
            x_t, noise = diffusion.q_sample(images, t)

            # Predict noise and compute MSE loss
            pred_noise = model(x_t, t, labels_cfg)
            loss = F.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"Epoch {epoch + 1:3d}/{epochs}  loss={avg:.4f}")

    torch.save(model.state_dict(), save_path)
    print(f"Saved checkpoint → {save_path}")
    return model, diffusion


if __name__ == "__main__":
    train()
