import torch
import torch.special as special
import torch.nn.functional as F

def compute_kl_gaussian_s(mu, logvar, prior_mean=0.0, prior_var=1.0):
    # var = torch.exp(logvar)
    # prior_var = torch.tensor(prior_var, device=mu.device)
    # kl = 0.5 * (torch.log(prior_var) - logvar + (var + (mu - prior_mean)**2) / prior_var - 1)
    # return kl.mean()
    return -2*logvar.sum()

# def compute_kl_gaussian_s(mu, logvar, prior_mean=0.0, prior_var=1.0):
#     var = torch.exp(logvar)
#     prior_var = torch.tensor(prior_var, device=mu.device)
#     kl = 0.5 * (torch.log(prior_var) - logvar + (var + (mu - prior_mean)**2) / prior_var - 1)
#     return kl.mean()

def compute_kl_gaussian(mu, logvar, prior_mean=0.0, prior_var=1.0):
    var = torch.exp(logvar)
    prior_var = torch.tensor(prior_var, device=mu.device)
    kl = 0.5 * (torch.log(prior_var) - logvar + (var + (mu - prior_mean)**2) / prior_var - 1)
    return kl.sum()

def compute_kl_gamma(phi_q, gamma_q, phi_p, gamma_p):
    phi_p = torch.tensor(phi_p, device=phi_q.device)
    gamma_p = torch.tensor(gamma_p, device=gamma_q.device)
    kl = (phi_q - phi_p) * special.digamma(phi_q) \
         - special.gammaln(phi_q) + special.gammaln(phi_p) \
         + phi_p * (torch.log(gamma_q) - torch.log(gamma_p)) \
         + phi_q * (gamma_p - gamma_q) / gamma_q
    return kl.sum()

def compute_kl_beta_copy(alpha_q, beta_q, alpha_p, beta_p):
    alpha_p = torch.tensor(alpha_p, device=alpha_q.device)
    beta_p = torch.tensor(beta_p, device=beta_q.device)
    kl = torch.lgamma(alpha_p) + torch.lgamma(beta_p) - torch.lgamma(alpha_p + beta_p) \
         - (torch.lgamma(alpha_q) + torch.lgamma(beta_q) - torch.lgamma(alpha_q + beta_q)) \
         + (alpha_q - alpha_p) * (special.digamma(alpha_q) - special.digamma(alpha_q + beta_q)) \
         + (beta_q - beta_p) * (special.digamma(beta_q) - special.digamma(alpha_q + beta_q))
    return kl.sum()

def compute_kl_beta(alpha_z, beta_z, alpha_q, beta_q):
    alpha_q = torch.tensor(alpha_q, device=alpha_z.device)
    beta_q = torch.tensor(beta_q, device=beta_z.device)
    kl = torch.lgamma(alpha_z) + torch.lgamma(beta_z) - torch.lgamma(alpha_z + beta_z) \
        + (alpha_z - alpha_q) * special.digamma(alpha_z) \
        + (beta_z-beta_q) * special.digamma(beta_z) \
        + (alpha_q + beta_q - alpha_z - beta_z) * special.digamma(alpha_z + beta_z)
    return kl.sum()

def compute_structural_energy(S, alpha_z, graph_template, d_sample):
    batch_size, _, H, W = S.shape
    energy = 0.0
    for i in range(batch_size):
        Si = S[i, 0]
        alphai = alpha_z[i, 0]
        di = d_sample[i, 0]
        for (u, v) in graph_template:
            sim = F.cosine_similarity(Si[u[0], u[1]].unsqueeze(0), Si[v[0], v[1]].unsqueeze(0), dim=0)
            energy += alphai[u[0], u[1]] * torch.exp(-di[u[0], u[1]] * sim)
    return energy / batch_size

import torch

def batch_points_to_soft_image(points, H, W, sigma=2.0):
    """
    points: (batch_size, num_points, 2), 每个点是(x, y)
    return: (batch_size, 1, H, W) soft pixel maps
    """
    batch_size, num_points, _ = points.shape
    device = points.device

    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')  # (H, W)
    xx = xx.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    yy = yy.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

    # points: (batch_size, num_points, 2) → (batch_size, num_points, 1, 1, 2)
    points = points.unsqueeze(2).unsqueeze(3)  # (batch_size, num_points, 1, 1, 2)

    # 计算每个点到每个pixel距离
    x0 = points[..., 0]  # (batch_size, num_points, 1, 1)
    y0 = points[..., 1]

    dist_squared = (xx - x0)**2 + (yy - y0)**2  # (batch_size, num_points, H, W)

    g = torch.exp(-dist_squared / (2 * sigma**2))  # Gaussian kernel

    # 对每个点求和
    g_sum = g.sum(dim=1, keepdim=True)  # (batch_size, 1, H, W)
    g_sum = g_sum / (g_sum.amax(dim=[2,3], keepdim=True) + 1e-8)  # 归一化到最大值1

    return g_sum


