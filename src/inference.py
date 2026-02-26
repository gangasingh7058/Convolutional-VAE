import torch
from model import CNN_VAE
from config import *
from torchvision.utils import save_image


def inference():

    CHECKPOINT_PATH="./anime_CNNVAE_model.pth"
    PREDICT_BATCH_SIZE=16

    config=get_config()
    model=CNN_VAE(config['h_dim'],
                    config['z_dim'])

    try:
        model.load_state_dict(torch.load(CHECKPOINT_PATH))
        print("Model Loaded Successfully")
    except:
        print(f"Unable to load checkpoint at => {CHECKPOINT_PATH}")
        return
    
    model.eval()

    with torch.no_grad():
        z=torch.randn(PREDICT_BATCH_SIZE,config['z_dim'])   
        output=model.decoder(z)
        save_image(output,f"generated_inference_images_.png",nrow=4)

            
if __name__=="__main__":
    inference()