import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import cosine_similarity_unfold, reparameterize, sample_gamma, q_to_curve
from utils import project_points_to_4channel_image, cosine_similarity_map
from utils import rowwise_cosine_similarity, project_points_to_4channel_image_pre
from losses import compute_kl_gaussian, compute_kl_beta, compute_kl_gamma, compute_structural_energy, compute_kl_gaussian_s
import pickle
from segmodule import ResNet18
from graph_util import draw_normalized_graph_warp_tensor, visualize_bias_magnitude_tensor
import numpy as np
from graph_util import construct_Graph, GCN, DeltaGCN
from torch_geometric.data import Data
from cnns import ResNet_s, ResNet_m, ResNet_m_rgb
from efficientunet import get_efficientunet_b2

def create_circular_mask(H):
    y = torch.arange(H).view(-1, 1)
    x = torch.arange(H).view(1, -1)
    
    center = (H - 1) / 2.0
    dist = torch.sqrt((x - center)**2 + (y - center)**2)
    
    mask = (dist > H / 2).float()  # 可改为 .bool() 视用途而定
    return mask

class Graph2Image(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(Graph2Image, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, output_channels, 3, padding=1),
            #nn.Tanh()
        )
        for param in self.parameters():
            if param.dim() > 1:  # For weights
                nn.init.xavier_uniform_(param)
            else:  # For biases
                nn.init.zeros_(param)

    def forward(self, x):
        return (self.conv(x)+1.0)/2.0

class SmallEncoder(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(SmallEncoder, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, output_channels, 3, padding=1)
        )
        for param in self.parameters():
            nn.init.constant_(param, 0.1)

    def forward(self, x):
        return self.conv(x)

class ImegeGraphP(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(ImegeGraphP, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, output_channels),
            nn.Tanh()
        )
        for param in self.parameters():
            nn.init.constant_(param, 0.1)

    def forward(self, x):
        return (self.conv(x)+1.0)/2.0
    
class IGDelta(nn.Module):
    def __init__(self, input_channels, output_channels):
        super(IGDelta, self).__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
        self.act1 = nn.ReLU()
        self.pool1 = nn.AdaptiveAvgPool2d(1)
        self.act2 = nn.Flatten()
        self.linear = nn.Linear(32 + int(output_channels/2.0), output_channels)
        self.act3 = nn.Tanh()
        for param in self.parameters():
            nn.init.constant_(param, 0.1)

    def forward(self, s, w):
        s1 = self.act2(self.pool1(self.act1(self.conv1(s))))
        # print(s1.shape, w.shape)
        s1_w = torch.cat([s1, w], dim=1)
        # print(s1_w.shape)
        return self.act3(self.linear(s1_w))


def gumbel_sigmoid_sample(logits, tau=1.0, hard=False):
    u = torch.rand_like(logits)
    g = -torch.log(-torch.log(u + 1e-10) + 1e-10)
    y = torch.sigmoid((logits + g) / tau)
    if hard:
        y_hard = (y > 0.5).float()
        y = (y_hard - y).detach() + y
    return y

class VesselSegModel(nn.Module):
    def __init__(self, device, h_scaler, w_scaler, clamp_rho=True, mask_ = False, mask_size=128):
        super(VesselSegModel, self).__init__()
        self.encoder_m = ResNet_m_rgb(num_in_ch=3, num_out_ch=6, num_block=6, bn=True)
        #SmallEncoder(1, 2)
        self.encoder_s = ResNet_s(num_in_ch=3, num_out_ch=2) #SmallEncoder(2, 2)
        #self.encoder_w = SmallEncoder(2, 2)
        # self.encoder_delta = SmallEncoder(2, 2)
        #self.decoder_z = SmallEncoder(3, 2)
        # self.decoder_z = SmallEncoder(3, 2)
        self.decoder_z = get_efficientunet_b2(
            out_channels=2, pretrained=False
        )#ResNet18()
        self.G_to_S = Graph2Image(4, 1)

        # self.phi0_rho = 1e-6
        # self.gamma0_rho = 2.0
        # self.phi0_d = 1e-4
        # self.gamma0_d = 2.0
        self.phi0_rho = 2.0
        self.gamma0_rho = 1e-6
        self.phi0_d = 2.0
        self.gamma0_d = 1e-4
        self.k = 5
        self.device = device#torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.scaler = torch.tensor([h_scaler, w_scaler]).to(device).unsqueeze(-1)
        
        S_path = "/mnt/nas/share2/home/liuke/prj/MIA/BayeVesselSeg/RV-ESA/statistics/CHASE_2/S.pkl"
        U_path = "/mnt/nas/share2/home/liuke/prj/MIA/BayeVesselSeg/RV-ESA/statistics/CHASE_2/U_sample.pkl"
        mean_graph_path = "/mnt/nas/share2/home/liuke/prj/MIA/BayeVesselSeg/RV-ESA/statistics/CHASE_2/graph_dict_sample.pkl"
        with open(S_path, 'rb') as f:
            self.S = torch.tensor(pickle.load(f).astype(np.float32)).to(self.device)
        with open(U_path, 'rb') as f:
            self.U = torch.tensor(pickle.load(f).astype(np.float32)).to(self.device)
        with open(mean_graph_path, 'rb') as f:
            self.mean_graph = pickle.load(f)
        self.mean_graph['E'] = torch.tensor(self.mean_graph['E'].astype(np.float32)).to(self.device)
        self.mean_graph['V'] = torch.tensor(self.mean_graph['V'].astype(np.float32)).to(self.device)
        self.mean_graph['coord'] = torch.tensor(self.mean_graph['coord'].astype(np.float32)).to(self.device)
        principle_n = self.S.shape[0] * 2
        self.T_num = self.mean_graph['E'].shape[2]  # 每条边有多少个点
        #self.encoder_w = ImegeGraphP(2, principle_n)
        self.encoder_w = ImegeGraphP(2, principle_n)
        self.encoder_delta = IGDelta(2, principle_n)

        self.res_edge_index = construct_Graph(self.mean_graph['E'], self.mean_graph['coord'].t(), self.mean_graph['V']).to(device)
        # 假设你已经准备好了 `data` 对象
        self.graph_model = GCN(in_channels=2, out_channels=4)  # 输入是 2D 坐标，输出是 4 维特征
        self.graph_delta = DeltaGCN(in_channels=2, out_channels=4)  # 输入是 2D 坐标，输出是 4 维特征
        self.clamp_rho = clamp_rho
        self.mask_ = mask_
        self.mask = create_circular_mask(mask_size).to(self.device)


    def calculate_G(self, z, w, S):
        b, _, H, W = z.shape
        # print(H, W)
        S_unfold = self.extract_patches(S, self.k)  # bs * h * w * k * k
        S_unfold = S_unfold.view(b, H, W, -1)  # bs * h * w * (k*k)
        
        batch_L_s = []
        batch_S_G = []
        batch_phi_d = []
        batch_gamma_d = []
        batch_presence = []
        batch_mu_delta = []
        batch_logvar_delta = []
        # print(w.shape)

        for batch_id in range(z.shape[0]):
            graph_rec = self.reconstruct_graph(w[batch_id])
            new_edges = torch.cat(graph_rec['E'], dim=-1)#.reshape(2,-1)
            new_coord = graph_rec['coord']
            new_coord = new_coord[:, ~torch.isinf(new_coord).any(dim=0)]
            node_features = torch.cat([new_edges, new_coord], dim=-1).t() # (vn, 2)
            graph_data = Data(x=node_features, edge_index=self.res_edge_index)
            graph_feature = self.graph_model(graph_data) #(vn, 2)

            num_nodes = new_coord.shape[-1]
            # nodes_features = graph_feature[-num_nodes:,:2]
            # edges_features = graph_feature[:-num_nodes,:2]
            nodes_features = graph_feature[-num_nodes:,:2]
            edges_features = graph_feature[:-num_nodes,:2]
            
            theta_vec = graph_feature[:,2:]
            theta_vec = theta_vec / theta_vec.norm(dim=-1, keepdim=True)  # 保证单位向量
            sin_theta, cos_theta = theta_vec[:, 0], theta_vec[:, 1]
            nodes_sin_theta = sin_theta[-num_nodes:]
            nodes_cos_theta = cos_theta[-num_nodes:]
            edges_sin_theta = sin_theta[:-num_nodes]
            edges_cos_theta = cos_theta[:-num_nodes]
            
            #batch_delta.append(graph_feature[:,2:])  # (vn, 4)
            # mu_delta = graph_feature[:, 2:4].flatten()
            # logvar_delta = graph_feature[:, 4:].flatten()
            delta_all = self.graph_delta(graph_data)

            mu_delta = delta_all[:, :2].flatten()
            mu_delta = torch.clamp(mu_delta, -1, 1)
            logvar_delta = delta_all[:, 2:].flatten()
            logvar_delta = torch.clamp(logvar_delta, -20, 0)

            batch_mu_delta.append(mu_delta.unsqueeze(0))
            batch_logvar_delta.append(logvar_delta.unsqueeze(0))

            delta_sample = reparameterize(mu_delta*0.1, logvar_delta).reshape(-1, 2)

            delta_node = delta_sample[-num_nodes:,:]
            delta_edge = delta_sample[:-num_nodes,:]
            
            #new_coord = (torch.tanh(new_coord + delta_node.t())+1)/2  # (2, vn)
            #new_edges = (torch.tanh(new_edges + delta_edge.t())+1)/2 # (2, num_edges * T_num)
            
            #######################################################################
            new_coord = torch.clamp(new_coord + delta_node.t(), 0, 1)  # (2, vn)
            new_edges = torch.clamp(new_edges + delta_edge.t(), 0, 1) # (2, num_ed
            #######################################################################
            
            #S_G_pre, I_G_index = project_points_to_4channel_image(coord=new_coord, edge_points=new_edges, H=H, W=W)
            S_G_pre, I_G_index = project_points_to_4channel_image_pre(coord=new_coord, edge_points=new_edges, \
                                                                      nodes_feature=nodes_features, edges_feature=edges_features, \
                                                                      nodes_sin_theta=nodes_sin_theta, nodes_cos_theta=nodes_cos_theta, \
                                                                      edges_sin_theta=edges_sin_theta, edges_cos_theta=edges_cos_theta, \
                                                                      H=H, W=W)
            if self.mask_==1:
                S_G_pre_mask = self.mask * S_G_pre[0] + (1.0 - self.mask) * (1-S_G_pre[0])  # (1, H, W)
                S_G = S_G_pre_mask.unsqueeze(0)  # (1, H, W)
            else:
            #S_G = self.G_to_S(S_G_pre)
                S_G = S_G_pre[0].unsqueeze(0)  # (1, H, W)
            I_neighbor = I_G_index.view(-1, self.T_num)
            E_start = list(I_neighbor[:, :(self.T_num-1)].flatten())
            E_end = list(I_neighbor[:, 1:].flatten())
            
            S_G_unfold = self.extract_patches(S_G.unsqueeze(0), self.k)  # bs * h * w * k * k
            S_G_unfold = S_G_unfold.view(H*W, -1)  # bs * h * w * (k*k)

            S_unfold_one = S_unfold[batch_id].view(H*W, -1)
            
            #C = cosine_similarity_unfold(S_unfold_one, S_G_unfold)  # (h*w, h*w)
            #C = C.view(H, W, H, W)  # (h, w, h, w)
            
            phi_d = self.phi0_d * torch.ones_like(z[batch_id])
            gamma_d = self.gamma0_d * torch.ones_like(z[batch_id]) + self.get_gamma_d(z[batch_id], S_G_unfold, S_unfold_one, I_G_index, E_start, E_end)
            
            gamma_d = gamma_d.detach()
            #d = sample_gamma(phi_d, gamma_d)
            L_s = self.compute_s_loss(z[batch_id], S_G_unfold, S_unfold_one, gamma_d, phi_d, I_G_index, E_start, E_end)
            # 全部append
            print(node_features.shape, delta_sample.shape, self.res_edge_index.shape)
            #fied = visualize_bias_magnitude_tensor(node_features, delta_sample, self.res_edge_index.t(), image_size=(256,256), image=S[0,0].detach().cpu().numpy())
            fied = visualize_bias_magnitude_tensor(S[0,0], node_features, delta_sample)
            batch_L_s.append(L_s)
            batch_S_G.append(S_G)            # (H, W)
            batch_phi_d.append(phi_d)         # (H, W)
            batch_gamma_d.append(gamma_d)     # (H, W)
            batch_presence.append(fied)#S_G_pre[0].unsqueeze(0))

        # 最后，拼回来
        batch_L_s = torch.stack(batch_L_s)  # (B,)
        batch_S_G = torch.stack(batch_S_G)  # (B, H, W)
        batch_phi_d = torch.stack(batch_phi_d)  # (B, H, W)
        batch_gamma_d = torch.stack(batch_gamma_d)  # (B, H, W)
        batch_presence = torch.stack(batch_presence)
        batch_logvar_delta = torch.stack(batch_logvar_delta)
        batch_mu_delta = torch.stack(batch_mu_delta)
        
        return {
            "L_s": batch_L_s.sum(),
            "S_G": batch_S_G,
            "phi_d": batch_phi_d,
            "gamma_d": batch_gamma_d,
            "presence": batch_presence,
            "mu_delta": batch_mu_delta,
            "logvar_delta": batch_logvar_delta,
        }
    
    def compute_s_loss_matrix(self, z, c_hat, gamma_d, phi_d, I_G_index, E_start, E_end, eps=1e-6):
        _, H, W = gamma_d.shape
        gamma_expand = gamma_d.reshape(H*W,1)
        c_hat_clipped = torch.clamp(c_hat.reshape(H*W,H*W), min=-gamma_expand + eps, max=gamma_expand - eps)
        M_neg_c = (1 - (-c_hat_clipped) / gamma_expand).pow(-phi_d.unsqueeze(1))  # (hw, hw)
        M_pos_c = (1 - (c_hat_clipped) / gamma_expand).pow(-phi_d.unsqueeze(1))  # (hw, hw)

        I_G = torch.zeros_like(gamma_d).flatten()
        I_G[I_G_index] = 1
        I_G = I_G.reshape(H, W)

        M_neg_c_temp = torch.zeros_like(M_neg_c)
        M_neg_c_temp[E_start, E_end] = M_neg_c[E_start, E_end]
        first_term = (I_G * z * (M_neg_c_temp.sum(dim=-1).reshape(H, W))).sum()
        
        M_pos_c_hw = M_pos_c.reshape(H*W, H, W)
        j_in_I_G = (M_pos_c_hw * I_G.unsqueeze(0)).reshape(H*W, H*W).sum(dim=-1).reshape(H, W)
        second_term = ((1-z) * j_in_I_G).sum()

        return first_term + second_term


    def compute_s_loss(self, z, S_G_unfold, S_unfold_one, gamma_d, phi_d, I_G_index, E_start, E_end, eps=1e-6):
        _, H, W = gamma_d.shape
        gamma_flat = gamma_d.flatten()
        z_flat = z.flatten()
        phi_d_flat = phi_d.flatten()

        I_1 = E_start
        J_1 = E_end
        
        
        c_1 = rowwise_cosine_similarity(S_G_unfold[I_1], S_unfold_one[J_1])        
        c_1_clip = torch.clamp(c_1, min=-gamma_flat[I_1] + eps, max=gamma_flat[I_1] - eps)
        M_1 = (1 - (-c_1_clip) / gamma_flat[I_1]).pow(-phi_d_flat[I_1])
        first_term = (z_flat[I_1]*M_1).sum()
        
        c_1_1 = rowwise_cosine_similarity(S_G_unfold[J_1], S_unfold_one[I_1])
        c_1_1_clip = torch.clamp(c_1_1, min=-gamma_flat[J_1] + eps, max=gamma_flat[J_1] - eps)
        M_1_1 = (1 - (-c_1_1_clip) / gamma_flat[J_1]).pow(-phi_d_flat[J_1])
        first_term += (z_flat[J_1]*M_1_1).sum()
        # first_term /= 2.0
        
        # c_1_neighbour = -rowwise_cosine_similarity(S_unfold_one[I_1], S_unfold_one[J_1])        
        # # c_1_clip = torch.clamp(c_1, min=-gamma_flat[I_1] + eps, max=gamma_flat[I_1] - eps)
        # # M_1 = (1 - (-c_1_clip) / gamma_flat[I_1]).pow(-phi_d_flat[I_1])
        # # first_term = (z_flat[I_1]*M_1).sum()
        # first_term += c_1_neighbour.sum()
        
        J_graph = I_G_index.flatten()
        #c_2 = cosine_similarity_unfold(S_G_unfold, S_unfold_one[J_graph])
        '''
        second_term = []
        for i in range(H*W):
            c_i = cosine_similarity_unfold(S_G_unfold[i], S_unfold_one[J_graph])
            c_i_clip = torch.clamp(c_i, min=-gamma_flat[i] + eps, max=gamma_flat[i] - eps)
            M_i = (1 - (c_i_clip) / gamma_flat[i]).pow(-phi_d_flat[i])
            second_term.append((1-z_flat[i]) * M_i.sum())
        second_term = torch.stack(second_term).sum()
        '''
        # c_2 = cosine_similarity_unfold(S_G_unfold, S_unfold_one[J_graph])
        c_2 = cosine_similarity_unfold(S_G_unfold[J_graph], S_unfold_one)
        
        c_2_clip = torch.clamp(c_2, min=-gamma_flat.unsqueeze(0) + eps, max=gamma_flat.unsqueeze(0) - eps)
        M_2 = (1 - (c_2_clip) / gamma_flat.unsqueeze(0)).pow(-phi_d_flat.unsqueeze(0))
        second_term = ((1-z_flat) * M_2.sum(dim=0)).sum()
        return first_term + second_term


    def compute_s_loss_matrix(self, z, c_hat, gamma_d, phi_d, I_G_index, E_start, E_end, eps=1e-6):
        _, H, W = gamma_d.shape
        HW = H * W
        gamma_flat = gamma_d.view(HW)
        phi_flat = phi_d.view(HW)
        z_flat = z.view(HW)

        # 构建 I_G
        I_G_flat = torch.zeros(HW, device=gamma_d.device)
        I_G_flat[I_G_index] = 1

        # 拿到采样边对应的 gamma 和 phi
        gamma_e = gamma_flat[E_start]
        phi_e = phi_flat[E_start]

        # 拿到采样边对应的 c_hat
        c_hat_sparse = c_hat.view(HW, HW)[E_start, E_end]  # 只取有用的
        
        # clip
        c_hat_clipped = torch.clamp(c_hat_sparse, min=-gamma_e + eps, max=gamma_e - eps)

        # 计算 M(-c) 和 M(c)
        M_neg = (1 - (-c_hat_clipped) / gamma_e).pow(-phi_e)
        
        M_pos = (1 - (c_hat_clipped) / gamma_e).pow(-phi_e)

        # first term
        z_e = z_flat[E_start]
        I_G_e = I_G_flat[E_start]
        first_term = (I_G_e * z_e * M_neg).sum()

        # second term
        I_G_j = I_G_flat[E_end]
        one_minus_z_e = (1 - z_flat[E_start])
        second_term = (one_minus_z_e * I_G_j * M_pos).sum()

        loss_b = first_term + second_term
        

        return first_term + second_term

    # def get_gamma_d(self, z, S_G_unfold, S_unfold_one, I_G_index, E_start, E_end):
    #     #(H*W, -1)
    #     # z: 1 x H x W
    #     res = torch.zeros_like(z).flatten()
    #     z_flat = z.flatten()
    #     I_G_index = list(I_G_index.flatten())
    #     z_1 = z_flat[E_start]
    #     first_term = rowwise_cosine_similarity(S_G_unfold[E_start], S_unfold_one[E_end])
    #     second_term = cosine_similarity_unfold(S_G_unfold[E_start], S_unfold_one[I_G_index]).sum(-1)

    #     case_1 = torch.clamp(z_1 * first_term - (1 - z_1) * second_term, min=0)
        
    #     total_index = list(range(S_unfold_one.shape[0]))
    #     non_graph_index = list(set(total_index) - set(I_G_index))
        
    #     case_2 = -torch.clamp((1 - z_flat[non_graph_index]) * cosine_similarity_unfold(S_G_unfold[non_graph_index], S_unfold_one[I_G_index]).sum(-1), max=0)

    #     res[E_start] = case_1
    #     res[non_graph_index] = case_2
        
    #     return res.reshape(z.shape[1:])


    def get_gamma_d(self, z, S_G_unfold, S_unfold_one, I_G_index, E_start, E_end):
        #(H*W, -1)
        # z: 1 x H x W
        res = torch.zeros_like(z).flatten()
        z_flat = z.flatten()
        I_G_index = list(I_G_index.flatten())
        z_1 = z_flat[E_start]

        first_term = rowwise_cosine_similarity(S_G_unfold[E_start], S_unfold_one[E_end])
        second_term = cosine_similarity_unfold(S_G_unfold[E_start], S_unfold_one[I_G_index]).sum(-1)

        case_1 = torch.clamp(z_1 * first_term - (1 - z_1) * second_term, min=0)
        
        total_index = list(range(S_unfold_one.shape[0]))
        non_graph_index = list(set(total_index) - set(I_G_index))
        
        case_2 = -torch.clamp((1 - z_flat[non_graph_index]) * cosine_similarity_unfold(S_G_unfold[non_graph_index], S_unfold_one[I_G_index]).sum(-1), max=0)

        res[E_start] = case_1
        res[non_graph_index] = case_2
        
        return res.reshape(z.shape[1:])

    def get_gamma_d_matrix(self, z, c, I_G_index, E_start, E_end):
        #c (H,W,H,W)
        # I_G (H,W)
        _, H, W = z.shape
        c_hw = c.view(H*W, H*W)
        I_G = torch.zeros_like(z).flatten()
        I_G[I_G_index] = 1
        I_G = I_G.reshape(H, W)
        c_temp = torch.zeros_like(c_hw)
        c_temp[E_start, E_end] = c_hw[E_start, E_end]
        first_term = z * (c_temp.sum(dim=-1).reshape(H, W))
        
        j_in_I_G = (c_hw.reshape(H*W, H, W) * I_G.unsqueeze(0)).reshape(H*W, H*W).sum(dim=-1).reshape(H, W)
        second_term = (1-z) * j_in_I_G
        
        
        case_1 = torch.clamp(first_term - second_term, min=0)
        case_2 = -torch.clamp(second_term, max=0)
        
        all_case = I_G * case_1 + (1-I_G) * case_2
        return all_case
        
        
    def reconstruct_graph(self, w):
        """
        w: (new_n,) tensor，pca_score
        self.U: (feature_dim, new_n)
        self.S: (new_n, new_n)
        self.mean_gra: 平均图
        T: 曲线每条edge有多少点 (通常20)
        vn: 节点个数
        """
        T = self.T_num

        # Step 1: shooting_vector = weighted principal components
        s = torch.sqrt(torch.diag(self.S))  # s shape (new_n,)
        weighted_w = w * s  # (new_n,)
        shooting_vector = (self.U @ weighted_w).flatten()  # (feature_dim,)

        # Step 2: 解析shooting_vector
        feature_dim = shooting_vector.numel()
        exist_n = len(self.mean_graph['E'])  # 平均图有多少条边

        edge_vectors = shooting_vector[:2*T*exist_n].view(exist_n, 2, T)
        coord_offsets = shooting_vector[2*T*exist_n:].view(2, -1)
        num_nodes = coord_offsets.shape[1]

        # Step 3: 重建每条边
        new_edges = []
        for i in range(exist_n):
            mean_q = self.mean_graph['E'][i]  # (2,T)
            new_q = mean_q + edge_vectors[i]
            new_curve = q_to_curve(new_q)
            #new_edges.append(new_curve)
            new_edges.append(self.scaler * new_curve)
        # Step 4: 重建节点坐标
        mean_coord = self.mean_graph['coord']  # (2, vn)
        # new_coord = mean_coord + coord_offsets  # (2, vn)

        new_coord = self.scaler * (mean_coord + coord_offsets)  # (2, vn)
        # Step 5: 组装成新的图
        new_graph = {
            'V': self.mean_graph['V'],  # 保持原来V矩阵连边方式
            'E': new_edges,      # 新的曲线
            'coord': new_coord,  # 新节点位置
        }
        return new_graph


    def calculate_prior(self, x, infer=False):
        mu_m, logvar_m = torch.chunk(self.encoder_m(x), 2, dim=1)
        logvar_m = torch.clamp(logvar_m, -20, 0)
        m_sample = reparameterize(mu_m, logvar_m)

        #input_s = torch.cat([x, m_sample], dim=1)
        input_s = x
        mu_s, logvar_s = torch.chunk(self.encoder_s(input_s), 2, dim=1)
        logvar_s = torch.clamp(logvar_s, -20, 0)
        s_sample = reparameterize(mu_s, logvar_s)

        phi_rho = self.phi0_rho + 0.5
        gamma_rho = self.gamma0_rho + 0.5 * (x - m_sample - s_sample).pow(2)
        
        phi_rho = phi_rho
        gamma_rho = gamma_rho.detach()
        # rho_sample = sample_gamma(phi_rho * torch.ones_like(x), gamma_rho)
        rho_sample = phi_rho * torch.ones_like(x)/ gamma_rho
        if self.clamp_rho:
            rho_sample = torch.clamp(rho_sample, 1e4, 1e8)

        # mu_d, logvar_d = torch.chunk(self.landmark_net(s_sample), 2, dim=1)
        # phi_d = F.softplus(mu_d)
        # gamma_d = F.softplus(logvar_d) + 1e-6
        # # d_sample = sample_gamma(phi_d, gamma_d)
        # d_sample = phi_d / gamma_d
        
        #input_z = torch.cat([s_sample, d_sample, delta_sample, w_sample], dim=1)
        #input_z = torch.cat([s_sample, delta_sample], dim=1)
        input_z = s_sample
        alpha_z, beta_z = torch.chunk(self.decoder_z(input_z.repeat(1, 3, 1, 1)), 2, dim=1)

        alpha_z = torch.nn.functional.softplus(alpha_z)
        beta_z = torch.nn.functional.softplus(beta_z)
        #z_sample = torch.distributions.Beta(alpha_z, beta_z).rsample()
        z_sample = alpha_z / (alpha_z + beta_z)
        if infer:
            return z_sample
        #z_sample = torch.clamp(z_sample, 1e-6, 1-(1e-6))
        
        #z_sample = gumbel_sigmoid_sample(z_sample, tau=0.1, hard=True)


        input_w = torch.cat([s_sample, z_sample], dim=1) #z_sample #torch.cat([s_sample], dim=1)
        mu_w, logvar_w = torch.chunk(self.encoder_w(input_w), 2, dim=1)
        logvar_w = torch.clamp(logvar_w, -20, 0)
        w_sample = reparameterize(mu_w, logvar_w)
        w_sample = torch.softmax(w_sample, dim=-1)

        #input_delta = torch.cat([s_sample, d_sample, w_sample], dim=1)
        # input_delta = torch.cat([s_sample, z_sample], dim=1) #s_sample #torch.cat([s_sample], dim=1)
        # mu_delta, logvar_delta = torch.chunk(self.encoder_delta(input_delta, w_sample), 2, dim=1)
        # logvar_delta = torch.clamp(logvar_delta, -20, 0)
        # mu_delta = torch.clamp(mu_delta, -1, 1)
        # delta_sample = reparameterize(mu_delta, logvar_delta)
        a_sample = reparameterize(m_sample, 1/rho_sample)

        return {
            "m": m_sample,
            "s": s_sample,
            "rho": rho_sample,
            "w": w_sample,
            "z": z_sample,
            "a": a_sample,
            # "delta": delta_sample,
            "mu_m": mu_m,
            "logvar_m": logvar_m,
            "mu_s": mu_s,
            "logvar_s": logvar_s,
            "phi_rho": phi_rho,
            "gamma_rho": gamma_rho,
            "mu_w": mu_w,
            "logvar_w": logvar_w,
            # "mu_delta": mu_delta,
            # "logvar_delta": logvar_delta,
            "alpha_z": alpha_z,
            "beta_z": beta_z,
        }


    def compute_loss(self, x, hat_parameter):
        # reconstruct loss
        reconstruction_loss = ((x - hat_parameter["m"] - hat_parameter["s"])**2 * hat_parameter["rho"]).mean()
        # KL loss
        kl_m = compute_kl_gaussian(hat_parameter["mu_m"], hat_parameter["logvar_m"], prior_var=0.5)
        kl_s = compute_kl_gaussian_s(hat_parameter["mu_s"], hat_parameter["logvar_s"])
        #### Do we need rho Gamma prior here? ####
        #kl_rho = compute_kl_gamma(hat_parameter["phi_rho"], hat_parameter["gamma_rho"], 1.0, 1.0)
        #kl_d = compute_kl_gamma(hat_parameter["mu_d"], hat_parameter["logvar_d"], 1.0, 1.0)
        ##########################################
        kl_w = compute_kl_gaussian(hat_parameter["mu_w"], hat_parameter["logvar_w"])
        #kl_delta = compute_kl_gaussian(hat_parameter["mu_delta"], hat_parameter["logvar_delta"])
        kl_z = compute_kl_beta(hat_parameter["alpha_z"], hat_parameter["beta_z"], 2.0, 2.0)
        # structure loss
        #structure_loss = self.compute_structural_energy(hat_parameter["s"], hat_parameter["alpha_z"], graph_template=[], d_sample=hat_parameter["d"])
        G_related = self.calculate_G(hat_parameter["z"], hat_parameter["w"], hat_parameter["s"])
        kl_delta = compute_kl_gaussian(G_related["mu_delta"], G_related["logvar_delta"])
        Nomalization = x.numel() * 1.0
        return {
            "reconstruction_loss": reconstruction_loss/Nomalization,
            "kl_m": kl_m/Nomalization,
            "kl_s": kl_s/Nomalization,
            #"kl_rho": kl_rho,
            #"kl_d": kl_d,
            "kl_w": kl_w/Nomalization,
            "kl_delta": kl_delta/Nomalization,
            "kl_z": kl_z/Nomalization,
            "L_s": G_related["L_s"]/Nomalization,
            "S_G": G_related["S_G"],
            "phi_d": G_related["phi_d"],
            "gamma_d": G_related["gamma_d"],
            "presence": G_related["presence"],
            "mu_delta": G_related["mu_delta"],
            "logvar_delta": G_related["logvar_delta"],
        }

    def extract_patches(self, x, k):
        """
        x: (batch_size, channels=1, H, W)
        k: patch size
        returns: (batch_size, H, W, k, k)
        """
        unfold = nn.Unfold(kernel_size=k, padding=k//2)
        patches = unfold(x)  # shape: (batch_size, k*k, H*W)
        batch_size, kk, hw = patches.shape

        patches = patches.transpose(1, 2)  # (batch_size, H*W, k*k)
        patches = patches.reshape(batch_size, int(hw**0.5), int(hw**0.5), k, k)  # (batch_size, H, W, k, k)
        return patches
    
    def constraint_loss_S_G(self, S_G, presence, epsilon=1e-6):
        mask = (presence > 0)
        target = presence[mask].detach().float()
        output = S_G[mask]
        output = torch.clamp(output, min=epsilon, max=1-epsilon)
        loss = (target-output)**2
        return loss.mean()

    def compute_loss_gnn(self, x, hat_parameter):
        # reconstruct loss
        reconstruction_loss = ((x - hat_parameter["m"] - hat_parameter["s"])**2 * hat_parameter["rho"]).mean()
        # KL loss
        kl_m = compute_kl_gaussian(hat_parameter["mu_m"], hat_parameter["logvar_m"], prior_var=0.5)
        kl_s = compute_kl_gaussian_s(hat_parameter["mu_s"], hat_parameter["logvar_s"])
        #### Do we need rho Gamma prior here? ####
        #kl_rho = compute_kl_gamma(hat_parameter["phi_rho"], hat_parameter["gamma_rho"], 1.0, 1.0)
        #kl_d = compute_kl_gamma(hat_parameter["mu_d"], hat_parameter["logvar_d"], 1.0, 1.0)
        ##########################################
        kl_w = compute_kl_gaussian(hat_parameter["mu_w"], hat_parameter["logvar_w"])
        #kl_delta = compute_kl_gaussian(hat_parameter["mu_delta"], hat_parameter["logvar_delta"])
        kl_z = compute_kl_beta(hat_parameter["alpha_z"], hat_parameter["beta_z"], 2.0, 2.0)
        # structure loss
        #structure_loss = self.compute_structural_energy(hat_parameter["s"], hat_parameter["alpha_z"], graph_template=[], d_sample=hat_parameter["d"])
        G_related = self.calculate_G(hat_parameter["z"], hat_parameter["w"], x)
        kl_delta = compute_kl_gaussian(G_related["mu_delta"], G_related["logvar_delta"])
        Nomalization = x.numel() * 1.0
        return {
            "reconstruction_loss": reconstruction_loss/Nomalization,
            "kl_m": kl_m/Nomalization,
            "kl_s": kl_s/Nomalization,
            #"kl_rho": kl_rho,
            #"kl_d": kl_d,
            "kl_w": kl_w/Nomalization,
            "kl_delta": kl_delta/Nomalization,
            "kl_z": kl_z/Nomalization,
            "L_s": G_related["L_s"]/Nomalization,
            "S_G": G_related["S_G"],
            "phi_d": G_related["phi_d"],
            "gamma_d": G_related["gamma_d"],
            "presence": G_related["presence"],
            "mu_delta": G_related["mu_delta"],
            "logvar_delta": G_related["logvar_delta"],
        }

    def forward(self, x):
        z = self.calculate_prior(x, infer=True)
        return z

    # def forward(self, x):
    #     hat_parameter = self.calculate_prior(x)
    #     loss_dict = self.compute_loss(x, hat_parameter)
    #     loss_dict["constraint"] = 0#self.constraint_loss_S_G(loss_dict['S_G'], loss_dict['presence'])
    #     hat_parameter["d"] = loss_dict['phi_d'] / loss_dict['gamma_d']
    #     return hat_parameter, loss_dict
    
    def train_gnn_only(self, x, gnn):
        hat_parameter = self.calculate_prior(x)
        loss_dict = self.compute_loss_gnn(x, hat_parameter)
        loss_dict["constraint"] = 0#self.constraint_loss_S_G(loss_dict['S_G'], loss_dict['presence'])
        hat_parameter["d"] = loss_dict['phi_d'] / loss_dict['gamma_d']
        return hat_parameter, loss_dict