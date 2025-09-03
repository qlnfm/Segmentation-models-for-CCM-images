import os
import torch
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
import torch.optim as optim
from tqdm import tqdm
from loss import SoftCLDiceLoss
from loader import Dataset

os.environ['HF_ENDPOINT'] = "https://hf-mirror.com"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
print(torch.version.cuda)  # PyTorch 编译用的 CUDA 版本
print(torch.version.__version__)  # PyTorch 版本
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))


class Trainer:
    def __init__(
            self,
            model: smp.base.SegmentationModel,
            encoder: str,
    ):
        self.model = model(
            encoder_name=encoder,
            encoder_weights="imagenet",
            in_channels=1,
            classes=1,
        )

    def train(
            self,
            data_dir,
            data_names=('train_coarse', 'train', 'val', 'test'),
            batch_size=4,
            augmentation=True,
            pretrain=True,
            num_epochs_stage1=10,
            num_epochs_stage2=250,
            early_stop=3,
            lr=1e-3,
            save_path='best_model.pth',
    ):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ====== Dataset & DataLoader ======
        coarse_train_dataset = Dataset(f'./{data_dir}/{data_names[0]}', augmentation=augmentation)
        coarse_train_loader = DataLoader(coarse_train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

        fine_tune_dataset = Dataset(f'./{data_dir}/{data_names[1]}', augmentation=augmentation)
        fine_tune_loader = DataLoader(fine_tune_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        val_dataset = Dataset(f'./{data_dir}/{data_names[2]}')
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        test_dataset = Dataset(f'./{data_dir}/{data_names[3]}')
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

        print('Data loading is complete.')

        # ====== 2. 模型、损失函数 & 优化器 ======
        model = self.model

        # loss_fn = smp.losses.DiceLoss(mode='binary')
        loss_fn = SoftCLDiceLoss(alpha=0.5, region='dice', skel_iter=6).to(device)
        model.to(device)

        best_val_loss = float('inf')

        if pretrain:
            print("--- Stage 1: Pre-training on coarse data ---")
            optimizer_stage1 = optim.Adam(model.parameters(), lr=lr)

            for epoch in range(num_epochs_stage1):
                model.train()
                epoch_train_loss = 0.0
                for images, masks in tqdm(coarse_train_loader):
                    images, masks = images.to(device), masks.to(device)
                    outputs = model(images)
                    loss = loss_fn(outputs, masks)
                    optimizer_stage1.zero_grad()
                    loss.backward()
                    optimizer_stage1.step()
                    epoch_train_loss += loss.item()

                avg_train_loss = epoch_train_loss / len(coarse_train_loader)
                print(f"Stage 1, Epoch {epoch + 1}/{num_epochs_stage1}, Training Loss: {avg_train_loss:.4f}")
        else:
            print('Skip Stage 1.')

        print("\n--- Stage 2: Fine-tuning on fine data ---")
        optimizer_stage2 = optim.Adam(model.parameters(), lr=lr)
        early_stop_num = 0

        for epoch in range(num_epochs_stage2):
            model.train()
            epoch_train_loss = 0.0
            for images, masks in tqdm(fine_tune_loader):
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = loss_fn(outputs, masks)
                optimizer_stage2.zero_grad()
                loss.backward()
                optimizer_stage2.step()
                epoch_train_loss += loss.item()

            avg_train_loss = epoch_train_loss / len(fine_tune_loader)

            model.eval()
            epoch_val_loss = 0.0
            with torch.no_grad():
                for images, masks in val_loader:
                    images, masks = images.to(device), masks.to(device)
                    outputs = model(images)
                    loss = loss_fn(outputs, masks)
                    epoch_val_loss += loss.item()

            avg_val_loss = epoch_val_loss / len(val_loader)

            print(
                f"Stage 2, Epoch {epoch + 1}/{num_epochs_stage2}, Fine-tune Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}")

            if avg_val_loss < best_val_loss:
                print(f"Validation loss improved from {best_val_loss:.4f} to {avg_val_loss:.4f}. Saving model...")
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), save_path)
                early_stop_num = 0
            else:
                early_stop_num += 1

            # 早停策略
            if early_stop_num >= early_stop:
                print("\nEarly stop.")
                break

        print("\nTraining and fine-tuning finished.")

        print("--- Starting final evaluation on Test Set ---")
        model.load_state_dict(torch.load(save_path))
        model.eval()

        # loss_fn = smp.losses.DiceLoss(mode='binary')
        loss_fn = SoftCLDiceLoss(alpha=0.5, region='dice', skel_iter=6).to(device)

        final_test_loss = 0.0
        with torch.no_grad():
            for images, masks in test_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = loss_fn(outputs, masks)
                final_test_loss += loss.item()

        avg_final_test_loss = final_test_loss / len(test_loader)

        print(f"Final model loaded from '{save_path}'.")
        print(f"Final performance on Test Set - Test Dice: {(1 - avg_final_test_loss):.4f}")
        return avg_final_test_loss
