# Anime Face Dataset Training with CNN-VAE
import torch
from torch import nn, optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from datasets import load_dataset

from model import CNN_VAE
from config import *

print("Training on Anime Face Dataset")

config = get_config()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using Device => {DEVICE}")
print(f"Batch Size -> {config['batch_size']}")
print(f"Num Epochs -> {config['epochs']}")

# Model
model = CNN_VAE(
    h_dim=config['h_dim'],
    z_dim=config['z_dim']
).to(DEVICE)

dataset = load_dataset(
    "imagefolder",
    data_dir="../../DataSets/Anime_Face_Dataset"
)

# Transform pipeline
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# Apply transforms
def transform_example(example):
    example["image"] = transform(example["image"])
    return example

dataset = dataset.with_transform(transform_example)

# Training split
train_dataset = dataset["train"]

# DataLoader
dataloader = DataLoader(
    train_dataset,
    batch_size=config['batch_size'],
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

# Optimizer and Loss
optimizer = optim.Adam(model.parameters(), lr=config['lr'])
loss_fn = nn.BCELoss(reduction="sum")

loss_record = []

def training_loop():
    model.train()
    for epoch in range(config['epochs']):
        total_loss = 0

        for batch in tqdm(dataloader):
            # HuggingFace returns dict
            x = batch["image"].to(DEVICE)

            x_reconstructed, mu, logvar = model(x)

            # Reconstruction loss
            reconstruction_loss = loss_fn(x_reconstructed, x)

            # KL Divergence
            kl_divergence_loss = -0.5 * torch.sum(
                1 + logvar - mu.pow(2) - torch.exp(logvar)
            )

            total_batch_loss = reconstruction_loss + kl_divergence_loss

            optimizer.zero_grad()
            total_batch_loss.backward()
            optimizer.step()

            total_loss += total_batch_loss.item()

        average_loss = total_loss / len(train_dataset)
        print(f"Epoch [{epoch+1}/{config['epochs']}], Average Loss: {average_loss:.2f}")

        loss_record.append(average_loss)

        # Generate images after each epoch
        with torch.no_grad():
            z_features = torch.randn(16, config['z_dim']).to(DEVICE)
            generated_images = model.decoder(z_features)
            save_image(generated_images, f"generated_images_E_{epoch+1}.png", nrow=4)

        print(f"Generated Image after epoch {epoch+1}")

    torch.save(model.state_dict(), "anime_CNNVAE_model.pth")
    print("Model saved as anime_CNNVAE_model.pth")


if __name__ == "__main__":
    training_loop()
