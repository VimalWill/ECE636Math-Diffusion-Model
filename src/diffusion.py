import torch


def linear_beta_schedule(T: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, T)


def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((steps / T + s) / (1 + s) * torch.pi / 2) ** 2
    alphas_cumprod = f / f[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(0, 0.999).float()


class DiffusionSchedule:
    """
    Precomputes noise schedule coefficients and implements the
    forward noising process q(x_t | x_0) and DDPM reverse sampling.
    """

    def __init__(self, T: int = 1000, schedule: str = "linear", device: str = "cpu"):
        self.T = T
        self.device = device

        betas = linear_beta_schedule(T) if schedule == "linear" else cosine_beta_schedule(T)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alphas_cumprod = alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = alphas_cumprod.sqrt().to(device)
        self.sqrt_one_minus_alphas_cumprod = (1 - alphas_cumprod).sqrt().to(device)

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward process: x_t = sqrt(ᾱ_t)*x_0 + sqrt(1-ᾱ_t)*ε"""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_1m_ab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_ab * x0 + sqrt_1m_ab * noise, noise

    @torch.no_grad()
    def p_sample(
        self,
        model,
        x_t: torch.Tensor,
        t: int,
        label: torch.Tensor,
        w: float = 0.0,
    ) -> torch.Tensor:
        """One DDPM reverse step with classifier-free guidance.

        ε̂ = (1+w)*ε_θ(x_t, t, y) - w*ε_θ(x_t, t, ∅)
        """
        t_tensor = torch.full((x_t.shape[0],), t, device=self.device, dtype=torch.long)

        eps_cond = model(x_t, t_tensor, label)
        if w > 0.0:
            null_label = torch.full_like(label, 10)  # null label index
            eps_uncond = model(x_t, t_tensor, null_label)
            eps = (1 + w) * eps_cond - w * eps_uncond
        else:
            eps = eps_cond

        beta_t = self.betas[t]
        alpha_t = self.alphas[t]
        sqrt_1m_ab = self.sqrt_one_minus_alphas_cumprod[t]

        mean = (1 / alpha_t.sqrt()) * (x_t - (beta_t / sqrt_1m_ab) * eps)

        if t == 0:
            return mean

        return mean + beta_t.sqrt() * torch.randn_like(x_t)

    @torch.no_grad()
    def sample(
        self,
        model,
        shape: tuple,
        label: torch.Tensor,
        w: float = 0.0,
    ) -> torch.Tensor:
        """Full reverse process: x_T ~ N(0,I) → x_0."""
        x = torch.randn(shape, device=self.device)
        for t in reversed(range(self.T)):
            x = self.p_sample(model, x, t, label, w=w)
        return x
