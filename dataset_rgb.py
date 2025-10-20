import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import random
import numpy as np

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


class JointTransformUnet:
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
            # 随机亮度调整
        if random.random() < 0.5:
            brightness_factor = random.uniform(0.8, 1.2)
            image = TF.adjust_brightness(image, brightness_factor)

        # 随机对比度调整
        if random.random() < 0.5:
            contrast_factor = random.uniform(0.8, 1.2)
            image = TF.adjust_contrast(image, contrast_factor)

        # 随机色调调整
        if random.random() < 0.5:
            hue_factor = random.uniform(-0.05, 0.05)
            image = TF.adjust_hue(image, hue_factor)

        # 随机高斯噪声
        if random.random() < 0.3:
            np_img = np.array(image).astype('float32') / 255.0
            noise = np.random.normal(0, 0.02, np_img.shape)
            np_img = np.clip(np_img + noise, 0, 1)
            image = Image.fromarray((np_img * 255).astype('uint8'))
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
    def __init__(self, image_all_folder, train=True, test=False, both=False, rescale_size=128, unsupervised=False):
        super(VesselDataset, self).__init__()
        image_folder = os.path.join(image_all_folder, "input")
        label_folder = os.path.join(image_all_folder, "label")

        self.image_paths = sorted([
            os.path.join(image_folder, fname)
            for fname in os.listdir(image_folder)
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.ppm'))
        ])
        self.label_paths = sorted([
            os.path.join(label_folder, fname)
            for fname in os.listdir(label_folder)
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.ppm'))
        ])

        self.train = train
        self.test = test
        self.both = both
        self.rescale_size = rescale_size
        self.uni_transform = JointTransform(rescale_size=(rescale_size, rescale_size))
        self.uni_transform_test = JointTransform_val(rescale_size=(rescale_size, rescale_size))
        self.unsupervised = unsupervised

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')  # RGB图像
        label = Image.open(self.label_paths[idx]).convert('L')  # 灰度标签

        if self.test:
            img, label = self.uni_transform_test(img, label)
            return img, label

        if self.train:
            img, label = self.uni_transform(img, label)
            return img, label

        # validation (非训练，非测试)
        if self.both:
            img, label = self.uni_transform(img, label)
        else:
            img, label = self.uni_transform_test(img, label)
        return img, label
    

class VesselDatasetUnet(Dataset):
    def __init__(self, image_all_folder, train=True, test=False, both=False, rescale_size=128, unsupervised=False):
        super(VesselDatasetUnet, self).__init__()
        image_folder = os.path.join(image_all_folder, "input")
        label_folder = os.path.join(image_all_folder, "label")

        self.image_paths = sorted([
            os.path.join(image_folder, fname)
            for fname in os.listdir(image_folder)
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.ppm'))
        ])
        self.label_paths = sorted([
            os.path.join(label_folder, fname)
            for fname in os.listdir(label_folder)
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.ppm'))
        ])

        self.train = train
        self.test = test
        self.both = both
        self.rescale_size = rescale_size
        self.uni_transform = JointTransformUnet(rescale_size=(rescale_size, rescale_size))
        self.uni_transform_test = JointTransform_val(rescale_size=(rescale_size, rescale_size))
        self.unsupervised = unsupervised

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')  # RGB图像
        label = Image.open(self.label_paths[idx]).convert('L')  # 灰度标签

        if self.test:
            img, label = self.uni_transform_test(img, label)
            return img, label

        if self.train:
            img, label = self.uni_transform(img, label)
            return img, label

        # validation (非训练，非测试)
        if self.both:
            img, label = self.uni_transform(img, label)
        else:
            img, label = self.uni_transform_test(img, label)
        return img, label