import os
import cv2
import numpy as np
import torch as th
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as BaseDataset


class Dataset(BaseDataset):
    def __init__(
            self,
            ccm_dir,
            images_dir_name='images',
            masks_dir_name='masks',
            augmentation=False,  # 默认不进行增强
    ):
        self.images_dir = os.path.join(ccm_dir, images_dir_name)
        self.masks_dir = os.path.join(ccm_dir, masks_dir_name)
        self.images_fps = sorted([os.path.join(self.images_dir, image_id) for image_id in os.listdir(self.images_dir)])
        self.masks_fps = sorted([os.path.join(self.masks_dir, image_id) for image_id in os.listdir(self.masks_dir)])

        self.augmentation = augmentation

    def __getitem__(self, i):
        # 如果进行数据增强，需要根据索引 i 映射到原始图像和变换类型
        if self.augmentation:
            # 8种变换：4种旋转 (0, 90, 180, 270) * 2种翻转 (无翻转, 左右翻转)
            orig_i = i // 8  # 原始图像的索引
            transform_type = i % 8  # 0-7，代表不同的变换
        else:
            orig_i = i
            transform_type = 0  # 仅返回原始图像

        with open(self.images_fps[orig_i], "rb") as f:
            buf = np.frombuffer(f.read(), np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

        with open(self.masks_fps[orig_i], "rb") as f:
            buf = np.frombuffer(f.read(), np.uint8)
            mask = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)

        # ====== 数据增强逻辑 ======
        if self.augmentation:
            # 左右翻转
            flip_h = (transform_type % 2 == 1)
            if flip_h:
                image = np.fliplr(image)
                mask = np.fliplr(mask)

            # 旋转
            k_rotations = transform_type // 2
            image = np.rot90(image, k_rotations)
            mask = np.rot90(mask, k_rotations)

        # 将图像数据归一化并转换为 float32
        image = (image / 255.0).astype(np.float32)
        # 将掩码数据转换为 float32 (假设掩码是0或255)，并归一化到0或1
        mask = (mask > 0).astype(np.float32)

        # numpy -> torch.Tensor
        image_tensor = th.from_numpy(image.copy()).unsqueeze(0)
        mask_tensor = th.from_numpy(mask.copy()).unsqueeze(0)

        return image_tensor, mask_tensor

    def __len__(self):
        # 如果进行数据增强，返回原数据集大小的8倍
        if self.augmentation:
            return len(self.images_fps) * 8
        else:
            return len(self.images_fps)


if __name__ == '__main__':
    dataset_no_aug = Dataset('./data/ccm')
    dataset_with_aug = Dataset('./data/ccm', augmentation=True)

    print(f"Dataset without augmentation has {len(dataset_no_aug)} samples.")
    print(f"Dataset with augmentation has {len(dataset_with_aug)} samples.")
    print("DataLoader is ready.")
