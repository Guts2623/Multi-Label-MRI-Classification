from torch.utils.data import DataLoader
import torch
from mri_dataset import MRIDataset
from pathlib import Path
import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
from torchvision import transforms

def combined_loss(class_criterion, recon_criterion, outputs, labels1, labels2, labels3, images):
    class_loss1 = class_criterion(outputs[1][:,0], labels1)
    class_loss2 = class_criterion(outputs[1][:,1], labels2)
    class_loss3 = class_criterion(outputs[1][:,2], labels3)

    class_batch_loss = class_loss1 + class_loss2 + class_loss3

    recon_loss = recon_criterion(outputs[0], images)

    return class_batch_loss + 0.5*recon_loss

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

def train(train_loader, val_loader, model, device, epochs):
    model = model.to(device)
    class_criterion = torch.nn.BCEWithLogitsLoss()
    recon_criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4) # initial -> weight_decay = 1e-4 | v2 -> weight_decay = 5e-4
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6)
    best_val_loss = float("inf")
    
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for epoch in range(epochs):
        model.train()
        correct = 0
        total_imgs = 0
        loss = 0.0
        for images, labels1, labels2, labels3 in train_loader:
            images = images.to(device)
            labels1 = labels1.to(device)
            labels2 = labels2.to(device)
            labels3 = labels3.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            batch_loss = combined_loss(class_criterion, recon_criterion, outputs, labels1, labels2, labels3, images)

            batch_loss.backward()
            optimizer.step()

            loss += batch_loss.item()

            total_imgs += images.size(0)
            preds = (torch.sigmoid(outputs[1]) >= 0.5)
            correct += ((preds[:,0] == labels1.bool()) & (preds[:,1] == labels2.bool()) & (preds[:,2] == labels3.bool())).sum().item()

        val_loss, val_acc, mse, psnr, ssim = validation(val_loader, model, device, class_criterion, recon_criterion)

        scheduler.step(val_loss)

        train_loss = loss/len(train_loader)
        train_losses.append(train_loss)
        train_acc = correct/total_imgs
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/best_encoder.pt")

        print(f"Epoch {epoch+1}: Train Loss -> {train_loss:.4f} | Train accuracy -> {train_acc:.4f} | Validation Loss -> {val_loss:.4f} | Validation accuracy -> {val_acc:.4f} | Current LR -> {optimizer.param_groups[0]["lr"]}, MSE -> {mse:.4f} | PSNR -> {psnr:.4f} | SSIM -> {ssim:.4f}")

    return train_losses, train_accs, val_losses, val_accs

def validation(val_loader, model, device, class_criterion, recon_criterion):
    model.eval()
    loss = 0.0
    correct = 0
    total_imgs = 0
    mse, psnr, ssim = 0, 0, 0
    with torch.no_grad():
        for images, labels1, labels2, labels3 in val_loader:
            images = images.to(device)
            labels1 = labels1.to(device)
            labels2 = labels2.to(device)
            labels3 = labels3.to(device)

            outputs = model(images)
            batch_loss = combined_loss(class_criterion, recon_criterion, outputs, labels1, labels2, labels3, images)

            loss += batch_loss.item()

            batch_mse, batch_psnr, batch_ssim = metrics(outputs[0], images)
            n = images.size(0)
            mse += batch_mse*n
            psnr += batch_psnr*n
            ssim += batch_ssim*n

            preds = (torch.sigmoid(outputs[1])>= 0.5)
            total_imgs += n
            correct += ((preds[:,0] == labels1.bool()) & (preds[:,1] == labels2.bool()) & (preds[:,2] == labels3.bool())).sum().item()

    avg_mse = mse/total_imgs
    avg_psnr = psnr/total_imgs
    avg_ssim = ssim/total_imgs
    accuracies = correct/total_imgs
    return loss/len(val_loader), accuracies, avg_mse, avg_psnr, avg_ssim
if __name__ == "__main__":
    torch.manual_seed(6)
    model_choice = input("Choose a model(1 - Encoder): ")
    model = None
    if int(model_choice) == 1:
        from encoder import Encoder
        model = Encoder()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    train_transform = transforms.Compose([transforms.ToTensor(), transforms.RandomRotation(degrees=10)])
    val_transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = MRIDataset(Path("dataset/train_labels.csv"), Path("dataset/train_images"), train_transform)
    val_dataset = MRIDataset(Path("dataset/val_labels.csv"), Path("dataset/val_images"), val_transform)
    train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True, num_workers = 4)
    val_loader = DataLoader(val_dataset, batch_size = 32, shuffle = False, num_workers = 4)
    train(train_loader, val_loader, model, device, 50)

