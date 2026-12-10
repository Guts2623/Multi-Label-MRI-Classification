import torch
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from mri_dataset import MRIDataset

def metrics(recon_images, images):
    recon_np = recon_images.detach().cpu().numpy()
    images_np = images.detach().cpu().numpy()
    mse_vals, psnr_vals, ssim_vals = [], [], []

    for recon, img in zip(recon_np, images_np):
        rec = recon[0]
        orig = img[0]

        mse = mean_squared_error(orig, rec)
        mse_vals.append(mse)
        if mse == 0:
            psnr_vals.append(100.0)
        else:
            psnr_vals.append(peak_signal_noise_ratio(orig, rec, data_range=1.0))
        ssim_vals.append(structural_similarity(orig, rec, data_range=1.0))
        
    return np.mean(mse_vals), np.mean(psnr_vals), np.mean(ssim_vals)

def test(test_loader, model, device):
    model = model.to(device)
    model.eval()
    total_imgs = 0
    mse, psnr, ssim = 0, 0, 0

    all_preds = []
    all_filenames = []

    with torch.no_grad():
        for images, filenames in test_loader:
            images = images.to(device)

            outputs = model(images)

            batch_mse, batch_psnr, batch_ssim = metrics(outputs[0], images)
            n = images.size(0)
            mse += batch_mse*n
            psnr += batch_psnr*n
            ssim += batch_ssim*n

            preds = (torch.sigmoid(outputs[1])>= 0.5).int().cpu().numpy()
            all_preds.append(preds)
            all_filenames.extend(filenames)
            total_imgs += n

    avg_mse = mse/total_imgs
    avg_psnr = psnr/total_imgs
    avg_ssim = ssim/total_imgs
    all_preds = np.concatenate(all_preds, axis=0)
    return all_filenames, all_preds, avg_mse, avg_psnr, avg_ssim

if __name__ == "__main__":
    model_choice = input("Choose a model(1 - Encoder): ")
    model = None
    if int(model_choice) == 1:
        from encoder import Encoder
        model = Encoder()
        model.load_state_dict(torch.load(r"models/best_encoder.pt"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    test_transform = transforms.Compose([transforms.ToTensor()])

    test_dataset = MRIDataset(None, Path("dataset/test_images"), test_transform)

    test_loader = DataLoader(test_dataset, batch_size = 32, shuffle = False, num_workers = 4)
    ids, preds, mse, psnr, ssmi = test(test_loader, model, device)

    print(f"MSE -> {mse:.4f} | PSNR -> {psnr:.4f} | SSMI -> {ssmi:.4f}")

    df = pd.DataFrame({"id": ids, "label1": preds[:,0], "label2": preds[:,1], "label3": preds[:,2]})
    df.to_csv("submission.csv", index=False)
