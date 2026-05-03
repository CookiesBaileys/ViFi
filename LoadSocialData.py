
import os.path as osp
import torch
from utilstools.dataset import get_dataset

# #这个函数为torch_geometric库数据的读取函数，以及数据类型的转换

def adjacency_matrix_to_edge_index(adjacency_matrix):
    edge_index = []
    num_nodes = adjacency_matrix.shape[0]

    for i in range(num_nodes):  # 遍历邻接矩阵，将非零元素的位置（即存在边的节点对）记录下来，形成边索引列表。
        for j in range(num_nodes):
            if adjacency_matrix[i][j] != 0:
                edge_index.append([i, j])

    # Transpose the edge list for PyTorch Geometric convention
    edge_index = torch.tensor(edge_index).t().contiguous()  # 一个二维的PyTorch张量edge_index，其中每列代表一条边（源节点，目标节点），符合PyTorch Geometric的约定（即先源节点后目标节点，并需要转置）。

    return edge_index

def edge_index_to_adjacency_matrix(edge_index, num_nodes):  # 表示图的边索引和节点数量。
    adjacency_matrix = torch.zeros((num_nodes, num_nodes))

    # Assuming edge_index is a tensor of shape (2, num_edges)
    # where each column represents an edge (source node, target node)
    for src, tgt in edge_index.t():
        adjacency_matrix[src][tgt] = 1  # 根据边索引创建一个邻接矩阵，其中存在边的位置标记为1
        adjacency_matrix[tgt][src] = 1  # Uncomment for undirected graph

    return adjacency_matrix

# 12个数据集，建议学习一下torch_geometric库函数的使用定义图卷积层，这样可以不用数据预处理。FutherGroup.py有个例子
# 'Cora', 'CiteSeer', 'PubMed', 'DBLP', 'Karate', 'WikiCS', 'Coauthor-CS', 'Coauthor-Phy','Amazon-Computers', 'Amazon-Photo', 'ogbn-arxiv', 'ogbg-code'
path = osp.expanduser('~/datasets')  # 设置了一个数据集路径path，并指定了数据集名称"Amazon-Photo"
path = osp.join(path, "Amazon-Photo")
dataset = get_dataset(path, "Amazon-Photo")  # 返回一个包含图数据的列表，其中dataset[0]是第一个图数据对象

data = dataset[0]

# 转化为临界矩阵的格式
adj=edge_index_to_adjacency_matrix(dataset.edge_index,  dataset[0].shape[0])

labels=dataset.y  # 提取标签

# 标签率的设置参考原始的loaddata代码