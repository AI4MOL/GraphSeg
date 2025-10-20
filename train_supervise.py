import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from vessel_model import VesselSegModel
from dataset import VesselDataset
from losses import compute_kl_gaussian, compute_structural_energy
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau

# torch.autograd.set_detect_anomaly(True)

UNSUPERVISED = False

def ce_loss(pred, target):
    """
    计算交叉熵损失
    :param pred: 预测值
    :param target: 真实值
    :return: 交叉熵损失
    """
    # 将预测值和真实值转换为长整型
    pred = pred.view(-1)
    target = target.view(-1)
    
    # 计算交叉熵损失
    loss = torch.nn.functional.binary_cross_entropy(pred, target, reduction='mean')
    
    return loss


# 检查所有tensor
def check_tensor(tensor, name="tensor"):
    if torch.isnan(tensor).any():
        print(f"[NAN] detected in {name}")
        exit(1)
    if torch.isinf(tensor).any():
        print(f"[INF] detected in {name}")
        exit(1)


def normalize_img(img):
    img_min = img.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
    img_max = img.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
    return (img - img_min) / (img_max - img_min + 1e-5)
if UNSUPERVISED:
    output_dir = './output'
    log_dir = os.path.join(output_dir,'logs/vessel_unsupervised')
else:
    output_dir = './output'
    log_dir = os.path.join(output_dir,'logs/vessel_supervised')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#device = 'cpu'

# CHASE_DB1
rescale_h = 128
rescale_w = 128
orig_h = 1024.0
orig_w = 1024.0
learning_rate = 0.001
kl_weight = 1.0#0.000001
structure_weight = 1.0
num_epochs = 1000
n_save = 1


transform = transforms.Compose([
    transforms.RandomRotation(10),  # 随机旋转 ±10度
    transforms.RandomHorizontalFlip(),  # 随机水平翻转
    transforms.RandomVerticalFlip(),  # 随机垂直翻转
    transforms.ToTensor(),  # 转换为张量
    #transforms.Normalize((0.5,), (0.5,)),  # 归一化
    #transforms.Lambda(lambda x: x / 255.0),
    transforms.Resize((rescale_h, rescale_w)),  # 调整图像大小为 256x256
    ])
transform_val = transforms.Compose([
    transforms.ToTensor(),  # 转换为张量
    #transforms.Normalize((0.5,), (0.5,)),  # 归一化
    #transforms.Lambda(lambda x: x / 255.0),
    transforms.Resize((rescale_h, rescale_w)),  # 调整图像大小为 256x256
    ])
transform_label = transforms.Compose([
    transforms.ToTensor(),  # 转换为张量
    transforms.Resize((rescale_h, rescale_w)),  # 调整图像大小为 256x256
    ])

if UNSUPERVISED:
    train_dataset = VesselDataset(image_all_folder="/mnt/nas/share2/home/liuke/prj/MIA/FSGNet/datasets/CHASE_DB/train", transform=transform)
else:
    train_dataset = VesselDataset(image_all_folder="/mnt/nas/share2/home/liuke/prj/MIA/FSGNet/datasets/CHASE_DB/train", train=False, transform=transform_val, transform_label=transform_label, both=True)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)

val_dataset = VesselDataset(image_all_folder="/mnt/nas/share2/home/liuke/prj/MIA/FSGNet/datasets/CHASE_DB/val", train=False, transform=transform_val, transform_label=transform_label)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

model = VesselSegModel(device, 1/orig_h, 1/orig_w).to(device)
#optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
optimizer = torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=1e-6
        )
scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)
writer = SummaryWriter(log_dir=log_dir)


for epoch in range(num_epochs):
    model.train()
    total_loss_epoch = 0
    with tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}") as pbar:
        for batch_idx, x in pbar:
            #print("@@@@ONE BATCH@@@@")
            if UNSUPERVISED:
                sample = x.to(device)
            else:
                sample = x[0].to(device)
                label = x[1].to(device)
            hat_parameter, outputs = model(sample)

            kl_loss = (outputs["kl_m"] + \
                    outputs["kl_w"] + \
                    outputs["kl_delta"] + \
                    outputs["kl_z"] + \
                    outputs["kl_s"]) +\
                    outputs["reconstruction_loss"] #/hat_parameter["rho"].sum().detach()
            # print(outputs["kl_m"].shape, outputs["kl_s"].shape, outputs["kl_w"].shape, outputs["kl_delta"].shape, outputs["kl_z"].shape)
            # print(outputs["reconstruction_loss"].shape, outputs["L_s"].shape)
            if UNSUPERVISED:
                total_loss = kl_weight * kl_loss + structure_weight * outputs["L_s"].mean()# + outputs["constraint"]
                pbar.set_postfix(recon_loss=outputs["reconstruction_loss"].item(), kl_loss=kl_weight *kl_loss.item(), L_s=structure_weight*outputs["L_s"].mean().item(), S_G_loss = outputs["constraint"].item())
            else:
                class_loss = ce_loss(hat_parameter["z"], label)
                total_loss = kl_weight * kl_loss \
                            + structure_weight * outputs["L_s"].mean() \
                            + class_loss
                pbar.set_postfix(recon_loss=outputs["reconstruction_loss"].item(), kl_loss=kl_weight *kl_loss.item(), \
                                L_s=structure_weight*outputs["L_s"].mean().item(), \
                                S_G_loss = outputs["constraint"].item(), \
                                class_loss=class_loss.item())
            # 检查所有tensor
            def check_tensor(tensor, name="tensor"):
                if torch.isnan(tensor).any():
                    print(f"[NAN] detected in {name}")
                if torch.isinf(tensor).any():
                    print(f"[INF] detected in {name}")

            optimizer.zero_grad()
            total_loss.backward()
            # 每次forward或loss之后检查
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # check_tensor(total_loss, "total_loss")
            # for name, param in model.named_parameters():
            #     if param.grad is not None:
            #         check_tensor(param.grad, f"grad of {name}")
            # print("###########ONE BACKWARD###########")
            optimizer.step()

            total_loss_epoch += total_loss.item()

            # "m": m_sample,
            # "s": s_sample,
            # "rho": rho_sample,
            # "d": d_sample,
            # "w": w_sample,
            # "z": z_sample,
            
            writer.add_scalar('Loss/reconstruct', outputs["reconstruction_loss"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/L_s', outputs["L_s"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/kl_m', outputs["kl_m"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/kl_s', outputs["kl_s"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/kl_w', outputs["kl_w"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/kl_delta', outputs["kl_delta"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/kl_z', outputs["kl_z"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/kl_loss', torch.mean(kl_loss).item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/G2I', outputs["constraint"].item(), epoch * len(train_loader) + batch_idx)
            writer.add_scalar('Loss/total', total_loss.item(), epoch * len(train_loader) + batch_idx)

            # 每几个batch记录一次可视化
            if batch_idx % 50 == 0:
                with torch.no_grad():
                    # 输入图像
                    input_images = sample[:n_save]  # 取前n_save张
                    # 重建图像
                    reconstructed = hat_parameter["m"][:n_save]  # 假设m是重建结果，取前n_save张

                    # S_G, phi_d, gamma_d
                    S_G = outputs["S_G"][:n_save]#.unsqueeze(1)  # (B, 1, H, W)
                    m = hat_parameter["m"][:n_save]#.unsqueeze(1)  # (B, 1, H, W)
                    s = hat_parameter["s"][:n_save]#.unsqueeze(1)  # (B, 1, H, W)
                    rho = hat_parameter["rho"][:n_save]#.unsqueeze(1)
                    d = hat_parameter["d"][:n_save]#.unsqueeze(1)
                    w = hat_parameter["w"][:n_save]#.unsqueeze(1)
                    z = hat_parameter["z"][:n_save]#.unsqueeze(1)
                    presence = outputs["presence"][:n_save]
                    
                    # 归一化到0-1区间以便可视化

                    writer.add_image('Input', make_grid(normalize_img(input_images), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('Appearance', make_grid(normalize_img(reconstructed), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('S_G', make_grid(normalize_img(S_G), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('presence',make_grid(normalize_img(presence), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('m', make_grid(normalize_img(m), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('s', make_grid(normalize_img(s), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('rho', make_grid(normalize_img(rho), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('d', make_grid(normalize_img(d), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    #writer.add_image('w', make_grid(normalize_img(w), nrow=n_save), epoch * len(train_loader) + batch_idx)
                    writer.add_image('z', make_grid(normalize_img(z), nrow=n_save), epoch * len(train_loader) + batch_idx)
    scheduler.step()
    avg_loss = total_loss_epoch / len(train_loader)
    writer.add_scalar('Loss/train', avg_loss, epoch)
    print(f"[Epoch {epoch}] Avg Loss: {avg_loss:.4f}")
    
    model.eval()
    val_loss_epoch = 0
    seg_acc = 0

    with torch.no_grad():
        for batch_idx, data in tqdm(enumerate(val_loader)):
            x = data[0].to(device)
            label = data[1].to(device)
            
            hat_parameter, outputs = model(x)

            kl_loss = outputs["kl_m"] + \
                      outputs["kl_w"] + \
                      outputs["kl_delta"] + \
                      outputs["kl_z"] + \
                      outputs["kl_s"] + \
                        outputs["reconstruction_loss"]  #/ hat_parameter["rho"].sum().detach()

            total_loss = kl_weight * torch.mean(kl_loss) + outputs["L_s"]
            val_loss_epoch += total_loss.item()
            if batch_idx % 50 == 0:
                # 输入图像
                input_images = x
                S_G = outputs["S_G"][0].unsqueeze(1)  # (B, 1, H, W)
                presence = outputs["presence"][0].unsqueeze(1)
                m = hat_parameter["m"][0].unsqueeze(1)  # (B, 1, H, W)
                s = hat_parameter["s"][0].unsqueeze(1)  # (B, 1, H, W)
                rho = hat_parameter["rho"][0].unsqueeze(1)
                d = hat_parameter["d"][0].unsqueeze(1)
                w = hat_parameter["w"][0].unsqueeze(1)
                z = hat_parameter["z"][0].unsqueeze(1)
                # 归一化到0-1区间以便可视化
                writer.add_image('Input_val', make_grid(normalize_img(input_images), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('S_G_val', make_grid(normalize_img(S_G), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('presence_val', make_grid(normalize_img(presence), nrow=n_save), epoch * len(val_loader) + batch_idx)                
                writer.add_image('m_val', make_grid(normalize_img(m), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('s_val', make_grid(normalize_img(s), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('rho_val', make_grid(normalize_img(rho), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('d_val', make_grid(normalize_img(d), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('w_val', make_grid(normalize_img(w), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('z_val', make_grid(normalize_img(z), nrow=n_save), epoch * len(val_loader) + batch_idx)
                writer.add_image('label', make_grid(label, nrow=n_save), epoch * len(val_loader) + batch_idx)
                # 归一化到0-1区间以便可视化
            # Compute classification accuracy for hat_parameter["z"] and label
            z_pred = (hat_parameter["z"] > 0.5).float()  # Predicted segmentation
            # print(f"z_pred: {z_pred.shape}, label: {label.shape}")
            correct_all = (z_pred == label)
            
            total_vessel = label[label==1].numel()
            correct_vessel = correct_all[label==1].sum().item()
            acc_vessel = correct_vessel/total_vessel
            
            total_bg = label[label!=1].numel()
            correct_bg = correct_all[label!=1].sum().item()
            acc_bg = correct_bg/total_bg
            
            seg_acc += ((acc_vessel+acc_bg)/2)

    avg_val_loss = val_loss_epoch / len(val_loader)
    avg_val_acc = seg_acc / len(val_loader)
    writer.add_scalar('Loss/val', avg_val_loss, epoch)
    writer.add_scalar('Segmentation/val', avg_val_acc, epoch)
    print(f"[Epoch {epoch}] Validation Avg Loss: {avg_val_loss:.4f}")
    print(f"[Epoch {epoch}] Segmentation Accuracy: {avg_val_acc:.4f}")
    ckpt_dir = os.path.join(log_dir, './checkpoints')
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)

    if epoch % 10 == 0:
        save_path = os.path.join(ckpt_dir, f"vessel_epoch_{epoch}.pth")
        torch.save(model.state_dict(), save_path)

writer.close()
