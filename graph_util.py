import torch
import numpy as np
from torch_geometric.nn import GCNConv

import torch
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image

import torch
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
import torch
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
import torch

def figure_to_tensor(fig, dpi=100):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    buf.close()
    plt.close(fig)
    return tensor

def draw_normalized_graph_warp_tensor(coords, bias, edges, image_size=(512, 512),
                                      image=None, color='cyan', scale=1.0,
                                      point_color='gray', title='Warped Sparse Grid (Normalized)'):
    """
    coords, bias: (N, 2), 值范围在 [0, 1]
    edges: (E, 2), 每条边是节点索引对
    image_size: (H, W)，最终绘制图像的大小
    image: optional gray image (H, W)
    return: (3, H, W) 图像 tensor
    """
    H, W = image_size
    coords = coords.detach().cpu().numpy() if isinstance(coords, torch.Tensor) else coords
    bias = bias.detach().cpu().numpy() if isinstance(bias, torch.Tensor) else bias
    edges = edges.detach().cpu().numpy() if isinstance(edges, torch.Tensor) else edges
    if image is not None and isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()

    # 映射到像素空间
    coords_pixel = coords * np.array([W, H])
    bias_pixel = bias * np.array([W, H]) * scale
    warped_pixel = coords_pixel + bias_pixel

    fig, ax = plt.subplots(figsize=(6, 6))
    if image is not None:
        ax.imshow(image, cmap='gray')

    # 画边线（warp 后）
    for i, j in edges:
        p1 = warped_pixel[i]
        p2 = warped_pixel[j]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=1)

    # 画节点
    ax.scatter(warped_pixel[:, 0], warped_pixel[:, 1], s=5, c=point_color)

    ax.set_title(title)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.tight_layout()
    return figure_to_tensor(fig)

def figure_to_tensor(fig, dpi=100):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight', pad_inches=0.1)
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    buf.close()
    plt.close(fig)
    return tensor  # shape: (3, H, W)

def to_numpy_safe(tensor):
    """
    将 tensor 转换为 numpy 数组，支持 torch.Tensor 和 numpy.ndarray。
    """
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    elif isinstance(tensor, np.ndarray):
        return tensor
    else:
        raise TypeError("Unsupported type: {}".format(type(tensor)))

def visualize_bias_magnitude_tensor(image, coords_norm, bias_norm, cmap='jet', point_size=90):
    """
    可视化节点偏置的模长（热力图），输出为 Tensor。
    - image: (H, W) numpy array
    - coords_norm: (N, 2) in [0, 1] range (torch or numpy)
    - bias_norm: (N, 2) in [0, 1] range (torch or numpy)
    """
    print(max(coords_norm[:, 0]), min(coords_norm[:, 0]), max(coords_norm[:, 1]), min(coords_norm[:, 1]))
    H, W = image.shape
    coords = to_numpy_safe(coords_norm) * np.array([W, H])
    bias = to_numpy_safe(bias_norm) * np.array([W, H])

    bias_magnitude = np.linalg.norm(bias, axis=1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image.detach().cpu().numpy(), cmap='gray')
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=bias_magnitude, cmap=cmap, s=point_size)
    fig.colorbar(sc, ax=ax, label='Bias Magnitude')
    ax.set_title("Bias Field Magnitude per Node")
    ax.axis('off')
    fig.tight_layout()

    return figure_to_tensor(fig)

class GCN(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(in_channels, 16)
        self.conv2 = GCNConv(16, out_channels)
        self.act = torch.nn.Softplus()

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        return self.act(x)


class DeltaGCN(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DeltaGCN, self).__init__()
        self.conv1 = GCNConv(in_channels, 16)
        self.conv2 = GCNConv(16, out_channels)
        self.act = torch.nn.Tanh()
        # 初始化所有参数为 0
        self._init_weights()

    def _init_weights(self):
        for conv in [self.conv1]:
            # GCNConv 内部是 Linear 层 lin
            if hasattr(conv, 'lin'):
                torch.nn.init.zeros_(conv.lin.weight)
                if conv.lin.bias is not None:
                    torch.nn.init.zeros_(conv.lin.bias)
            # GCNConv 还可能有 bias 参数（不在 lin 中）
            if hasattr(conv, 'bias') and conv.bias is not None:
                torch.nn.init.zeros_(conv.bias)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = torch.relu(x)
        x = self.conv2(x, edge_index)
        return x


def construct_Graph(E, V, adj):
    """
    Construct a graph from the edges, vertices, and adjacency matrix.

    Parameters:
    E (numpy.ndarray): The edges of the graph. N * 10 * 2
    V (numpy.ndarray): The vertices of the graph. M * 2
    adj (numpy.ndarray): The adjacency matrix of the graph. M * M

    Returns:
    dict: A dictionary containing the graph information.
    """
    print("E shape:", E.shape, "V shape:", V.shape, "adj shape:", adj.shape)
    T_num = E.shape[-1]
    num_edges = E.shape[0] * T_num
    V_exist = (~torch.isinf(V).any(dim=1))
    # print("V_exist.shape", V_exist.shape)
    s_node = []
    e_node = []
    s_reverse = []
    e_reverse = []
    adj_exist = adj[:, V_exist]
    adj_exist = adj_exist[V_exist, :]
    N_node = adj_exist.shape[0]
    edge_index = 0
    for i in range(N_node):
        for j in range(i+1, N_node):
            if adj_exist[i][j] != 0:
                #edge_index = adj[i][j].item() - 1 # start from 1

                # 节点

                s_node.append(int(i + num_edges))
                # 边
                # - 正
                for e_ind_ in range(T_num):
                    e_node.append(int(edge_index * T_num + e_ind_))
                    s_node.append(int(edge_index * T_num + e_ind_))
                e_node.append(int(j + num_edges))
                # - 反
                for reverse_i in range(1,T_num+2):
                    s_reverse.append(int(e_node[-reverse_i]))
                    e_reverse.append(int(s_node[-reverse_i]))
                # print(len(s_node), len(e_node), len(s_reverse), len(e_reverse))
                edge_index += 1

    s_node.extend(s_reverse)
    e_node.extend(e_reverse)
    res_edge_index = torch.cat([torch.tensor(np.array(s_node)).unsqueeze(0), torch.tensor(np.array(e_node)).unsqueeze(0)], dim=0)
    # print("res_edge_index.shape", res_edge_index.shape)
    return res_edge_index

