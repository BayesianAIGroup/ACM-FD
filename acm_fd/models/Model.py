import math
import torch
from torch import nn
from torch.nn import functional as F
from neuralop.models import FNO2d,FNO1d
import numpy as np

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)
    
class TimeEmbeddingFNO(nn.Module):
    def __init__(self, T, d_model, dim, width):
        assert d_model % 2 == 0
        super().__init__()
        emb = torch.arange(0, d_model, step=2) / d_model * math.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        assert list(emb.shape) == [T, d_model // 2]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        assert list(emb.shape) == [T, d_model // 2, 2]
        emb = emb.view(T, d_model)

        self.timembedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb, freeze=False),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, width),
        )

    def forward(self, t):
        emb = self.timembedding(t)
        return emb
    
class FNONet(nn.Module):
    def __init__(self,in_channels ,modes, n_layers, hidden_channels,time_embd_dim=12):
        super(FNONet, self).__init__()
        self.net=FNO2d(modes,modes,hidden_channels,in_channels=in_channels+2+time_embd_dim,n_layers=n_layers,out_channels=in_channels,use_mlp=True)
        self.time_embedder = TimeEmbeddingFNO(1000, 32, 32*4,time_embd_dim)
        
    def get_grid(self, shape):
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        device = next(self.parameters()).device  # Get device from model parameters
        gridx = torch.tensor(np.linspace(0, 1, size_x), dtype=torch.float, device=device)
        gridx = gridx.reshape(1, size_x, 1, 1).repeat([batchsize, 1, size_y, 1])
        gridy = torch.tensor(np.linspace(0, 1, size_y), dtype=torch.float, device=device)
        gridy = gridy.reshape(1, 1, size_y, 1).repeat([batchsize, size_x, 1, 1])
        return torch.cat((gridx, gridy), dim=-1)

    def forward(self, x, t):
        grid=self.get_grid(x[:,0,:,:].shape)
        temb = self.time_embedder(t)
        x = torch.cat((x,grid.permute(0,3,1,2),temb[:,:,None,None].repeat(1,1,grid.shape[1],grid.shape[2])),axis=1)
        x = self.net(x)
        return x

