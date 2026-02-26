# CNN-VAE — Anime Face Generation

A Convolutional Variational Autoencoder (CNN-VAE) for generating anime faces, built with PyTorch. The model learns a compressed latent representation of anime face images and can generate novel faces by sampling from the learned distribution.

## Architecture

```
Input (3×64×64)
    │
    ▼
┌─────────────────────────┐
│      Encoder (Conv)     │
│  Conv2d(3→32→64→128→256)│
│  Stride 2, ReLU         │
└────────────┬────────────┘
             │ Flatten (256×4×4 = 4096)
             ▼
      Linear → h_dim (512)
         ┌────┴────┐
         ▼         ▼
       μ (256)   log σ² (256)
         └────┬────┘
              │ Reparameterization
              │ z = μ + σ · ε
              ▼
┌─────────────────────────┐
│     Decoder (Deconv)    │
│  Linear → h_dim → 4096 │
│  Reshape → 256×4×4      │
│  ConvT2d(256→128→64→32→3)│
│  Sigmoid output         │
└─────────────────────────┘
             │
             ▼
     Output (3×64×64)
```

**Loss Function**: BCE Reconstruction Loss + KL Divergence

## Project Structure

```
CNN_VAE/
├── README.md
├── .gitignore
└── src/
    ├── config.py      # Hyperparameter configuration
    ├── model.py       # CNN-VAE model definition
    ├── train.py       # Training loop and data loading
    └── inference.py   # Generate images from a trained model
```

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- tqdm
- datasets (HuggingFace)

Install dependencies:

```bash
pip install torch torchvision tqdm datasets
```

## Dataset

This project uses an **Anime Face Dataset** stored locally. The dataset should be placed at:

```
../../DataSets/Anime_Face_Dataset/
```

Relative to the `src/` directory. The dataset is loaded via HuggingFace's `load_dataset` with `imagefolder` format — simply place your images in a subfolder (e.g., `train/`) inside the dataset directory.

## Configuration

All hyperparameters are defined in [`src/config.py`](src/config.py):

| Parameter    | Default | Description                        |
|--------------|---------|------------------------------------|
| `epochs`     | 40      | Number of training epochs          |
| `batch_size` | 256     | Batch size for DataLoader          |
| `lr`         | 3e-4    | Adam optimizer learning rate       |
| `h_dim`      | 512     | Hidden layer dimension             |
| `z_dim`      | 256     | Latent space dimension             |

## Usage

### Training

```bash
cd src
python train.py
```

The training script will:
1. Load and preprocess anime face images (resized to 64×64)
2. Train the CNN-VAE for the configured number of epochs
3. Generate a 4×4 grid of sampled images after each epoch (`generated_images_E_{epoch}.png`)
4. Save the final model weights to `anime_CNNVAE_model.pth`

### Inference (Generate Images)

```bash
cd src
python inference.py
```

This loads the saved checkpoint (`anime_CNNVAE_model.pth`), samples 16 latent vectors, and generates a 4×4 image grid saved as `generated_inference_images_.png`.

## How It Works

1. **Encoder** — A stack of 4 convolutional layers downsamples the 64×64 input to a 4×4 feature map, which is flattened and projected to produce the mean (μ) and log-variance (log σ²) of the latent distribution.

2. **Reparameterization Trick** — Samples `z = μ + σ · ε` (ε ~ N(0,1)) to allow gradient flow through the stochastic sampling step.

3. **Decoder** — Maps latent `z` back through linear layers and 4 transposed convolutions to reconstruct a 64×64 RGB image.

4. **Training Objective** — Minimizes `BCE(x, x̂) + KL(q(z|x) ‖ p(z))`, balancing reconstruction quality against latent space regularity.

## License

This project is for educational and research purposes.
