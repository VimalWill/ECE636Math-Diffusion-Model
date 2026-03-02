import torch
import matplotlib.pyplot as plt

from src.model import DiffusionModel
from src.diffusion import DiffusionSchedule


def sample_grid(
    checkpoint: str = "checkpoint.pt",
    T: int = 1000,
    schedule: str = "linear",
    guidance_scales: list = [0.0, 1.0, 3.0, 5.0],
    device: str = "cpu",
    out_path: str = "samples.png",
):
    """
    Generate one sample per digit (0-9) for each guidance scale w.
    Saves a grid of shape (len(guidance_scales), 10) to out_path.
    """
    model = DiffusionModel()
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval().to(device)

    diffusion = DiffusionSchedule(T=T, schedule=schedule, device=device)

    digits = list(range(10))
    n_scales = len(guidance_scales)

    fig, axes = plt.subplots(
        n_scales, len(digits),
        figsize=(len(digits) * 1.4, n_scales * 1.4),
    )
    # Ensure axes is always 2-D
    if n_scales == 1:
        axes = axes[None, :]

    for row, w in enumerate(guidance_scales):
        labels = torch.tensor(digits, device=device)
        samples = diffusion.sample(model, (len(digits), 1, 28, 28), labels, w=w)
        samples = ((samples.clamp(-1, 1) + 1) / 2).cpu()  # [-1,1] → [0,1]

        for col, digit in enumerate(digits):
            axes[row, col].imshow(samples[col, 0], cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(str(digit), fontsize=8)

        axes[row, 0].set_ylabel(f"w={w}", fontsize=8, rotation=0, labelpad=28, va="center")

    plt.suptitle("CFG: rows = guidance scale w, cols = digit label", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved → {out_path}")
    plt.show()


if __name__ == "__main__":
    sample_grid()
