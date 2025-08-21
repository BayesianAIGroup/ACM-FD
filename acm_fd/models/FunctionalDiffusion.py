import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

class Kernel(object):

    def __init__(self, K_u, ls, num_sources, H=64, W=64, device="cuda"):
        self.jitter = 1e-9
        self.K_u = K_u
        self.ls = ls
        self.num_sources = num_sources
        self.H = H
        self.W = W
        self.device = device
        X = np.linspace(0, 1, H)
        Y = np.linspace(0, 1, W)
        X, Y = np.meshgrid(X, Y)
        X = X.T
        Y = Y.T

        grid = torch.tensor(
            np.concatenate((X.reshape(-1, 1), Y.reshape(-1, 1)), axis=1),
            dtype=torch.float32,
            device=self.device,
        )

        matrix = self.get_kernel_matrix(grid)

        self.cho = torch.tensor(
            torch.linalg.cholesky(matrix), dtype=torch.float32, device=self.device
        ).repeat(num_sources, 1, 1)

       
    def get_kernel_matrix(self, X):
        ls = self.ls
        num_X = X.shape[0]
        K_u_u = self.K_u.kappa(X, X, ls)
        K_u_u = K_u_u + self.jitter * torch.eye(num_X, dtype=torch.float32, device=self.device)
        return K_u_u

    def get_noise_grid(self, x_0):
        cho = self.cho.repeat(x_0.shape[0], 1, 1, 1)
        noise = torch.randn(
            x_0.shape[0], self.num_sources, self.H * self.W, 1, dtype=torch.float32, device=self.device
        )
        return torch.matmul(cho, noise).reshape(x_0.shape[0], self.num_sources, self.H, self.W)

    
class Matern:

    def __init__(self, nu):
        self.nu = nu

    def kappa(self, x1, y1, ls):
        ls = ls.reshape(1, -1)
        x1 = x1 / ls
        y1 = y1 / ls
        x1_expanded = x1.unsqueeze(1)
        y1_expanded = y1.unsqueeze(0)
        dist = torch.norm(x1_expanded - y1_expanded, dim=-1)
        if self.nu == 0.5:
            K = torch.exp(-dist)
        elif self.nu == 1.5:
            K = dist * np.sqrt(3)
            K = (1.0 + K) * torch.exp(-K)
        elif self.nu == 2.5:
            K = dist * np.sqrt(5)
            K = (1.0 + K + K**2 / 3.0) * torch.exp(-K)
        elif self.nu == torch.inf:
            K = torch.exp(-(dist**2) / 2.0)
        return K


def extract(v, t, x_shape):
    """
    Extract some coefficients at specified timesteps, then reshape to
    [batch_size, 1, 1, 1, 1, ...] for broadcasting purposes.
    """
    device = t.device
    out = torch.gather(v, index=t, dim=0).float().to(device)
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


class GaussianDiffusionTrainer(nn.Module):
    def __init__(self, model, beta_1, beta_T, T, use_gp, ls, num_sources, H=64, W=64, device="cuda", mask_prob=0.5, use_channel_mask=True, use_global_mask=True, condition_masks=None):
        super().__init__()

        self.num_sources = num_sources
        self.model = model
        self.T = T
        self.ls = torch.tensor(ls, dtype=torch.float32, device=device)
        self.kernel = Kernel(Matern(torch.inf), self.ls, self.num_sources, H=H, W=W, device=device)
        self.use_gp = use_gp
        self.mask_prob = mask_prob
        self.use_channel_mask = use_channel_mask
        self.use_global_mask = use_global_mask
        self.condition_masks = condition_masks
        self.register_buffer("betas", torch.linspace(beta_1, beta_T, T).double())
        alphas = 1.0 - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        self.register_buffer("sqrt_alphas_bar", torch.sqrt(alphas_bar))
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - alphas_bar))

    def sample_noise(self, x_0):
        if self.use_gp:
            return self.kernel.get_noise_grid(x_0)
        else:
            return torch.randn_like(x_0)     
    def forward(self, x_0):
        loss = 0.0
        
        # Channel-wise masking
        if self.use_channel_mask:
            mask = (
                (torch.rand(x_0.shape[0], x_0.shape[1], device=x_0.device) < self.mask_prob).float()
            ).round()  
            t = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)
            noise = self.sample_noise(x_0)
            x_t = (
                extract(self.sqrt_alphas_bar, t, x_0.shape) * x_0
                + extract(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise
            )
            mask_expanded = (
                mask.unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, x_0.shape[-2], x_0.shape[-1])
            )
            noise = noise * (1.0 - mask_expanded)
            x_t[mask_expanded.bool()] = x_0[mask_expanded.bool()]

            loss += F.mse_loss(self.model(x_t, t), noise, reduction="none")

        # Global masking (spatial masking)
        if self.use_global_mask:
            mask_global = (
                (
                    torch.rand(
                        x_0.shape[0],
                        x_0.shape[1],
                        x_0.shape[2],
                        x_0.shape[3],
                        device=x_0.device,
                    )
                    < self.mask_prob
                ).float()
            ).round() 
            t_global = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)
            noise_global = self.sample_noise(x_0)
            x_t_global = (
                extract(self.sqrt_alphas_bar, t_global, x_0.shape) * x_0
                + extract(self.sqrt_one_minus_alphas_bar, t_global, x_0.shape)
                * noise_global
            )
            mask_expanded = mask_global

            noise_global = noise_global * (1.0 - mask_expanded)

            x_t_global[mask_expanded.bool()] = x_0[mask_expanded.bool()]

            loss += F.mse_loss(self.model(x_t_global, t_global), noise_global, reduction="none")
        if self.condition_masks:
            condition_masks = torch.tensor(self.condition_masks,device="cuda")
            num_functions = x_0.shape[1]
            choices = torch.zeros(condition_masks.size(0), num_functions, dtype=torch.float32, device="cuda")
            choices.scatter_(1, condition_masks, 1.0)
            print(choices)
            N = x_0.shape[0]
            sampled_items = torch.randint(0, choices.size(0), (N,), device=x_0.device)
            t_condition = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)
            mask_condition = choices[sampled_items]
            mask_condition = mask_condition.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_0.shape[-2], x_0.shape[-1])
            noise_condition = self.sample_noise(x_0)
            x_t_condition = (
                extract(self.sqrt_alphas_bar, t_condition, x_0.shape) * x_0
                + extract(self.sqrt_one_minus_alphas_bar, t_condition, x_0.shape) * noise_condition
            )
            noise_condition = noise_condition * (1.0 - mask_condition)
            x_t_condition[mask_condition.bool()] = x_0[mask_condition.bool()]
            loss +=  F.mse_loss(self.model(x_t_condition, t_condition), noise_condition,reduction="none")
            
        return loss

class GaussianDiffusionSampler(nn.Module):
    def __init__(self, model, beta_1, beta_T, T, use_gp, ls, num_sources, H=64, W=64, device="cuda"):
        super().__init__()
        self.use_gp = use_gp
        self.num_sources = num_sources
        self.ls = torch.tensor(ls, dtype=torch.float32, device=device)
        self.kernel = Kernel(Matern(torch.inf), self.ls, self.num_sources, H=H, W=W, device=device)
        self.model = model
        self.T = T
        self.register_buffer("betas", torch.linspace(beta_1, beta_T, T).double())
        alphas = 1.0 - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = F.pad(alphas_bar, [1, 0], value=1)[:T]
        self.register_buffer("alphas_bar", alphas_bar)
        self.register_buffer("alphas_bar_prev", alphas_bar_prev)
        self.register_buffer("coeff1", torch.sqrt(1.0 / alphas))
        self.register_buffer(
            "coeff2", self.coeff1 * (1.0 - alphas) / torch.sqrt(1.0 - alphas_bar)
        )
        self.register_buffer(
            "posterior_var", self.betas * (1.0 - alphas_bar_prev) / (1.0 - alphas_bar)
        )

    def sample_noise(self, x_0):
        if self.use_gp:
            return self.kernel.get_noise_grid(x_0)
        else:
            return torch.randn_like(x_0)     

    def predict_xt_prev_mean_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            extract(self.coeff1, t, x_t.shape) * x_t
            - extract(self.coeff2, t, x_t.shape) * eps
        )

    def p_mean_variance(self, x_t, t):
        var = torch.cat([self.posterior_var[1:2], self.betas[1:]])
        var = extract(var, t, x_t.shape)
        eps = self.model(x_t, t)
        xt_prev_mean = self.predict_xt_prev_mean_from_eps(x_t, t, eps=eps)
        return xt_prev_mean, var

    
    def sample(self, x_T, sample_indices):
        x_T[:,sample_indices,:,:] = self.sample_noise(x_T)[:,sample_indices,:,:]
        x_t = x_T
        xclone = x_t.detach().clone()
        cond_list = [i for i in range(x_T.shape[1]) if i not in sample_indices]
        for time_step in reversed(range(self.T)):
            xtemp = xclone.detach().clone()
            noise = self.sample_noise(x_T)
            x_t[:, cond_list, :, :] = xtemp[:,cond_list, :, :]
            t = (
                x_t.new_ones(
                    [
                        x_T.shape[0],
                    ],
                    dtype=torch.long,
                )
                * time_step
            )
            mean, var = self.p_mean_variance(x_t=x_t, t=t)
            if time_step > 0:
                noise = self.sample_noise(x_t)
            else:
                noise = 0
            x_t = mean + torch.sqrt(var) * noise
            assert torch.isnan(x_t).int().sum() == 0, "nan in tensor."
        x_0 = x_t
        return x_0[:,sample_indices,:,:]
    
