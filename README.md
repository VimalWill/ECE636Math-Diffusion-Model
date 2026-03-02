# ECE 636 Project 1: Classifier-Free Guidance in Diffusion Models

Conditional MNIST digit generation using a diffusion model with classifier-free guidance (CFG).

## Project Structure

```
mid_project/
├── src/
│   ├── Dataset.py      # MNIST dataloader, normalized to [-1, 1]
│   ├── model.py        # Small U-Net denoiser ε_θ(x_t, t, y)
│   └── diffusion.py    # Noise schedule, forward process, DDPM sampling
├── train.py            # Training script
├── sample.py           # Sampling + CFG grid generation
└── docs/
    └── Project-1-Diffusion-Models.pdf
```

## Setup

```bash
pip install torch torchvision matplotlib
```

## Usage

**Train:**
```bash
python train.py
# saves checkpoint.pt
```

**Sample:**
```bash
python sample.py
# saves samples.png — a grid of digits 0-9 across guidance scales w
```

To use a GPU, pass `device="cuda"` in the `train()` / `sample_grid()` calls.

## Method

- **Forward process:** $x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$, linear schedule, $T=1000$
- **Training:** MSE on predicted noise; labels dropped to null with $p=0.15$ for CFG
- **Inference:** $\hat\epsilon = (1+w)\,\epsilon_\theta(x_t,t,y) - w\,\epsilon_\theta(x_t,t,\varnothing)$

## Results

Samples generated at guidance scales $w \in \{0, 1, 3, 5\}$:

![samples](samples.png)

Higher $w$ → sharper, more class-consistent digits. Lower $w$ → more diversity.

## Config

| Parameter | Value |
|-----------|-------|
| T (steps) | 1000 |
| Schedule | Linear |
| Epochs | 20 |
| Batch size | 128 |
| Learning rate | 2e-4 |
| p_uncond | 0.15 |
| Model params | ~348K |
| Hardware | Intel i7-12700H (CPU) |
