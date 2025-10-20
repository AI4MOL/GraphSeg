import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from graphseg import VesselSegModel
from vessel_model_rgb_SG import VesselSegModel as model_sg
from dataset_rgb import VesselDataset
from losses import compute_kl_gaussian, compute_structural_energy
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau
import argparse
from metrics import normalize_img, calculate_dice, calculate_soft_dice, calculate_metrics, evaluate_segmentation_metrics
import time
from torchinfo import summary
from fvcore.nn import FlopCountAnalysis, parameter_count_table
from ptflops import get_model_complexity_info
test_path = "/mnt/nas/share2/home/liuke/prj/MIA/BayesianVessel/output/logs/ALL_all/checkpoints/vessel_epoch_20.pth"

parser = argparse.ArgumentParser(description="Train Vessel Segmentation Model")
parser.add_argument('--dataset_name', type=str, required=True, help='Name of the dataset (e.g., DRIVE, CHASE_DB1)')
parser.add_argument('--exp', type=str)
parser.add_argument('--epoch', type=str)
parser.add_argument('--mask', type=int, default=0, help='Use mask or not')
parser.add_argument('--hw', type=int, default=128, help='Test the model')
args = parser.parse_args()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'###########device {device}#####')
# vessel_best_epoch_19.pth
ckpt_path = f'/mnt/nas/share2/home/liuke/prj/MIA/BayesianVessel/output/logs/{args.exp}/checkpoints/vessel_best_epoch_{args.epoch}.pth'
rescale_h = args.hw
rescale_w = args.hw
orig_h = 1024.0
orig_w = 1024.0
learning_rate = 0.001
kl_weight = 1.0#0.000001
structure_weight = 1.0
num_epochs = 1000
n_save = 1

exp_name = args.exp
output_dir = './output'
if args.hw != 128:
    log_dir = os.path.join(output_dir,f'logs/rgb_{exp_name}_{args.dataset_name}_{args.epoch}_{str(args.hw)}')
else:
    log_dir = os.path.join(output_dir,f'logs/rgb_{exp_name}_{args.dataset_name}_{args.epoch}')
writer = SummaryWriter(log_dir=log_dir)

test_dataset = VesselDataset(image_all_folder=f"/mnt/nas/share2/home/liuke/prj/MIA/FSGNet/datasets/{args.dataset_name}/train", test=True, rescale_size=args.hw)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

if 'sg' in args.exp:
    model = model_sg(device, 1/orig_h, 1/orig_w, mask_ = args.mask, mask_size=args.hw).to(device)
else:
    model = VesselSegModel(device, 1/orig_h, 1/orig_w,  mask_ = args.mask, mask_size=args.hw).to(device)

# model.load_state_dict(torch.load(ckpt_path, map_location='cpu'), strict=True)

if os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model_dict = model.state_dict()

    # Filter out keys with mismatched shapes
    filtered_ckpt = {k: v for k, v in ckpt.items() if k in model_dict and v.shape == model_dict[k].shape}

    # Update the model's state_dict with the filtered checkpoint
    model_dict.update(filtered_ckpt)
    model.load_state_dict(model_dict)

    print(f"Loaded weights from {ckpt_path}, matching keys: {len(filtered_ckpt)}/{len(ckpt)}")
else:
    print(f"Checkpoint not found at {ckpt_path}")

acc_all = []
dice_all = []
soft_dice_all = []
f1_all = []
sensitivity_all = []
specificity_all = []
ca_all = []
model.eval()
print(f"@@@@@@@@TEST ON {args.exp} ON {args.dataset_name}@@@@@@@@@@@@@@@")
for i, (image, label) in tqdm(enumerate(test_loader)):
    image = image.to(device)
    label = label.to(device)
    # ✅ 1. 打印模型结构和参数量
    print("🔍 模型结构与参数量：")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} ({total_params / 1e6:.2f} Million)")
    with torch.no_grad():
        # ✅ 2. 计算 FLOPs
        print("\n⚙️ FLOPs 统计：")
        # flops = FlopCountAnalysis(model, image)
        
        with torch.cuda.device(0):
            macs, params = get_model_complexity_info(model, (3, 256, 256), as_strings=True)
            print(f"FLOPs: {macs}, Params: {params}")
        # print(f"Total FLOPs: {flops.total() / 1e9:.2f} GFLOPs")
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        # time.sleep(10)  # 等待1秒以确保输出稳定
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        # time.sleep(10)  # 等待1秒以确保输出稳定
        start = time.time()
        z = model(image)
        end = time.time()
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        print(f"\n⏱️ 推理时间: {(end - start) * 1000:.2f} ms")
        if torch.cuda.is_available():
            mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
            print(f"💾 GPU最大内存占用: {mem_mb:.2f} MB")
            print(f'###########device {device}#####')
        break
        input_images = image
        S_G = outputs["S_G"]#[0].unsqueeze(1)  # (B, 1, H, W)
        presence = outputs["presence"]#[0].unsqueeze(1)
        m = hat_parameter["m"]#[0].unsqueeze(1)  # (B, 1, H, W)
        mu_m = hat_parameter["mu_m"]#[0].unsqueeze(1)  # (B, 1, H, W)
        mu_s = hat_parameter["mu_s"][0].unsqueeze(1)
        s = hat_parameter["s"][0].unsqueeze(1)  # (B, 1, H, W)
        rho = hat_parameter["rho"]#[0].unsqueeze(1)
        print("@@@rho.shape", rho.shape)
        d = hat_parameter["d"][0].unsqueeze(1)
        w = hat_parameter["w"][0].unsqueeze(1)
        z = hat_parameter["z"][0].unsqueeze(1)
        if "a" in hat_parameter:
            a = hat_parameter["a"]#[0].unsqueeze(1)
            writer.add_image('vis/a', make_grid(normalize_img(a), nrow=n_save), i)
            writer.add_image('vis/img_recovery', make_grid(normalize_img(a+s), nrow=n_save), i)
        # 归一化到0-1区间以便可视化 
        writer.add_image('vis/d-', make_grid(normalize_img(1/d), nrow=n_save), i)
        
        writer.add_image('vis/mu_s', make_grid(normalize_img(mu_s), nrow=n_save), i)
        writer.add_image('vis/mu_m', make_grid(normalize_img(mu_m), nrow=n_save), i)
        writer.add_image('vis/Input_test', make_grid(normalize_img(input_images), nrow=n_save), i)
        writer.add_image('vis/S_G_test', make_grid(normalize_img(S_G), nrow=n_save), i)
        writer.add_image('vis/presence_test', make_grid(normalize_img(presence), nrow=n_save), i)                
        writer.add_image('vis/m_test', make_grid(normalize_img(m), nrow=n_save), i)
        writer.add_image('vis/s_test', make_grid(normalize_img(s), nrow=n_save), i)
        writer.add_image('vis/rho_test', make_grid(normalize_img(rho), nrow=n_save), i)
        writer.add_image('vis/d_test', make_grid(normalize_img(d), nrow=n_save), i)
        writer.add_image('vis/w_test', make_grid(normalize_img(w), nrow=n_save), i)
        writer.add_image('vis/z_test', make_grid(normalize_img(z), nrow=n_save), i)
        writer.add_image('vis/label', make_grid(label, nrow=n_save), i)
        
        # 计算指标
        metrics = evaluate_segmentation_metrics(z, label, from_logits=False)
        writer.add_scalar('test/accuracy_test', metrics['accuracy'], i)
        writer.add_scalar('test/f1_score_test', metrics['f1_score'], i)
        writer.add_scalar('test/sensitivity_test', metrics['sensitivity'], i)
        writer.add_scalar('test/specificity_test', metrics['specificity'], i)
        writer.add_scalar('test/dice_test', metrics['dice'], i)
        writer.add_scalar('test/soft_dice_test', metrics['soft_dice'], i)
        writer.add_scalar('test/ca', metrics['ca'], i)
        acc_all.append(metrics['accuracy'])
        dice_all.append(metrics['dice'])
        soft_dice_all.append(metrics['soft_dice'])
        f1_all.append(metrics['f1_score'])
        sensitivity_all.append(metrics['sensitivity'])
        specificity_all.append(metrics['specificity'])
        ca_all.append(metrics['ca'])
writer.add_scalar('final/acc_mean', sum(acc_all)/len(acc_all), 0)
writer.add_scalar('final/dice_mean', sum(dice_all)/len(dice_all), 0)
writer.add_scalar('final/soft_dice_mean', sum(soft_dice_all)/len(soft_dice_all), 0)
writer.add_scalar('final/f1_mean', sum(f1_all)/len(f1_all), 0)
writer.add_scalar('final/sensitivity_mean', sum(sensitivity_all)/len(sensitivity_all), 0)
writer.add_scalar('final/specificity_mean', sum(specificity_all)/len(specificity_all), 0)
writer.add_scalar('final/ca_mean', sum(ca_all)/len(ca_all), 0)
writer.close()
print(f"acc_mean: {sum(acc_all)/len(acc_all)}")
print(f"dice_mean: {sum(dice_all)/len(dice_all)}")
print(f"soft_dice_mean: {sum(soft_dice_all)/len(soft_dice_all)}")
print(f"f1_mean: {sum(f1_all)/len(f1_all)}")
print(f"sensitivity_mean: {sum(sensitivity_all)/len(sensitivity_all)}")
print(f"specificity_mean: {sum(specificity_all)/len(specificity_all)}")
print(f"ca_mean: {sum(ca_all)/len(ca_all)}")
    