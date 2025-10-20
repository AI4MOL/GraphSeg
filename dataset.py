import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from torchvision import transforms
import torchvision.transforms.functional as TF
import random

class JointTransform:
    def __init__(self, rescale_size=(256, 256)):
        self.rescale_size = rescale_size

    def __call__(self, image, label):
        # 同步旋转
        angle = random.uniform(-10, 10)
        image = TF.rotate(image, angle)
        label = TF.rotate(label, angle, interpolation=TF.InterpolationMode.NEAREST)

        # 同步水平翻转
        if random.random() < 0.5:
            image = TF.hflip(image)
            label = TF.hflip(label)

        # 同步垂直翻转
        if random.random() < 0.5:
            image = TF.vflip(image)
            label = TF.vflip(label)

        # Resize
        image = TF.resize(image, self.rescale_size)
        label = TF.resize(label, self.rescale_size, interpolation=TF.InterpolationMode.BILINEAR)

        # ToTensor
        image = TF.to_tensor(image) * 2.0 - 1.0  # RGB: [0,1] → [-1,1]
        #label = TF.to_tensor(label).float()      # shape: [1, H, W]
        label = (TF.pil_to_tensor(label).float()/255 > 0.2).float()  # 输出 long 类型 (H, W)

        return image, label


class JointTransform_val:
    def __init__(self, rescale_size=(256, 256)):
        self.rescale_size = rescale_size

    def __call__(self, image, label):
        # Resize
        image = TF.resize(image, self.rescale_size)
        label = TF.resize(label, self.rescale_size, interpolation=TF.InterpolationMode.BILINEAR)

        # ToTensor
        image = TF.to_tensor(image) * 2.0 - 1.0
        #label = TF.to_tensor(label).float()
        label = (TF.pil_to_tensor(label).float()/255 > 0.2).float()  # 输出 long 类型 (H, W)
        return image, label

class VesselDataset(Dataset):
    def __init__(self, image_all_folder, transform=None, transform_label=None, train=True, both=False, test=False, rescale_size=128):
        super(VesselDataset, self).__init__()
        image_folder = os.path.join(image_all_folder, "input")
        label_folder = os.path.join(image_all_folder, "label")
        self.image_paths = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if img.endswith('.png') or img.endswith('.jpg') or img.endswith('.tif') or img.endswith('.ppm') or img.endswith('.JPG')]
        self.label_paths = [os.path.join(label_folder, img) for img in os.listdir(label_folder) if img.endswith('.png') or img.endswith('.jpg') or img.endswith('.tif') or img.endswith('.ppm') or img.endswith('.JPG')]
        self.transform = transform
        self.transform_label = transform_label
        self.train = train
        self.uni_transform = JointTransform(rescale_size=(rescale_size, rescale_size))
        self.uni_transform_test = JointTransform_val(rescale_size=(rescale_size, rescale_size))
        self.both = both
        self.test = test

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('L')  # 灰度图
        if self.test:
            label_path = self.label_paths[idx]
            label = Image.open(label_path).convert('L')
            img, label = self.uni_transform_test(img, label)
            return img, label
        if not self.train:
            label_path = self.label_paths[idx]
            label = Image.open(label_path).convert('L')
            if self.both:
                img, label = self.uni_transform(img, label)
                return img, label
            if self.transform:
                label = self.transform_label(label)
                img = self.transform(img)
                label = (label > 0.2).float()
            return img*2.0-1.0, label
        if self.transform:
            img = self.transform(img)
            img = img * 2.0 - 1.0
        return img