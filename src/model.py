import torch
from torch import nn


class CNN_VAE(nn.Module):

  def __init__(self,h_dim: int,z_dim: int):
    super(CNN_VAE, self).__init__()

    # Convolution
    self.convolution=nn.Sequential(
        nn.Conv2d(in_channels=3,out_channels=32,kernel_size=4,stride=2,padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=32,out_channels=64,kernel_size=4,stride=2,padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=64,out_channels=128,kernel_size=4,stride=2,padding=1),
        nn.ReLU(),
        nn.Conv2d(in_channels=128,out_channels=256,kernel_size=4,stride=2,padding=1),
        nn.ReLU(),

    )

    self.flatten=nn.Flatten()

    #Encoder
    self.flatten_2hidden=nn.Linear(in_features=4096,out_features=h_dim)

    self.hidden_2mue=nn.Linear(in_features=h_dim,out_features=z_dim)
    self.hidden_2logsigma=nn.Linear(in_features=h_dim,out_features=z_dim)

    #Decoder
    self.z_2hidden=nn.Linear(in_features=z_dim,out_features=h_dim)
    self.hidden_2flatten=nn.Linear(in_features=h_dim,out_features=4096)

    #Inverse Convolute
    self.inverseConlution=nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )


  def encoder(self,x):
    convolution=self.convolution(x)
    flatten=self.flatten(convolution)

    hidden=self.flatten_2hidden(flatten)
    z_mue=self.hidden_2mue(hidden)
    z_logvar=self.hidden_2logsigma(hidden)

    return z_mue,z_logvar

  def decoder(self,z):
    hidden=self.z_2hidden(z)
    flatten=self.hidden_2flatten(hidden)

    flatten=flatten.view(-1,256,4,4)
    x_reconstruct=self.inverseConlution(flatten)

    return x_reconstruct

  def forward(self,x):
    z_mue,z_logvar=self.encoder(x)

    # logvar → sigma
    sigma = torch.exp(0.5 * z_logvar)

    # Repameterization
    epsilon=torch.randn_like(sigma)
    z=z_mue+sigma*epsilon

    x_reconstructed=self.decoder(z)

    return x_reconstructed,z_mue,z_logvar
