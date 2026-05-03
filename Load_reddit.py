import os
import os.path as osp
from typing import Callable, List, Optional

import numpy as np
import scipy.sparse as sp
import torch

from torch_geometric.data import (
    Data,
    InMemoryDataset,
    download_url,
    extract_zip,
)
from torch_geometric.utils import coalesce

##这个函数为Reddit数据的读取函数
class Reddit(InMemoryDataset):
    r"""The Reddit dataset from the `"Inductive Representation Learning on
    Large Graphs" <https://arxiv.org/abs/1706.02216>`_ paper, containing
    Reddit posts belonging to different communities.

    Args:
        root (str): Root directory where the dataset should be saved.
        transform (callable, optional): A function/transform that takes in an
            :obj:`torch_geometric.data.Data` object and returns a transformed
            version. The data object will be transformed before every access.
            (default: :obj:`None`)
        pre_transform (callable, optional): A function/transform that takes in
            an :obj:`torch_geometric.data.Data` object and returns a
            transformed version. The data object will be transformed before
            being saved to disk. (default: :obj:`None`)

    **STATS:**

    .. list-table::
        :widths: 10 10 10 10
        :header-rows: 1

        * - #nodes
          - #edges
          - #features
          - #classes
        * - 232,965
          - 114,615,892
          - 602
          - 41
    """

    url = 'https://data.dgl.ai/dataset/reddit.zip'

    def __init__(  # 构造函数 首先调用父类的构造函数，然后加载处理后的数据（假设处理后的数据存储在self.processed_paths[0]指定的路径）。
        self,
        root: str,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
    ):
        super().__init__(root, transform, pre_transform)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> List[str]:  # 返回一个列表，包含原始数据文件的名称。在这个例子中，有两个文件
        return ['reddit_data.npz', 'reddit_graph.npz']

    @property
    def processed_file_names(self) -> str:  # 返回一个字符串，表示处理后的数据文件的名称
        return 'data.pt'

    def download(self):
        path = download_url(self.url, self.raw_dir)  # 从指定的URL下载数据集，解压到原始数据目录（self.raw_dir），然后删除下载的压缩文件
        extract_zip(path, self.raw_dir)
        os.unlink(path)

    def process(self):
        data = np.load(osp.join(self.raw_dir, 'reddit_data.npz'))
        x = torch.from_numpy(data['feature']).to(torch.float)  # 从 'reddit_data.npz' 文件中加载特征（x）、标签（y）和节点类型（split）
        y = torch.from_numpy(data['label']).to(torch.long)
        split = torch.from_numpy(data['node_types'])

        adj = sp.load_npz(osp.join(self.raw_dir, 'reddit_graph.npz'))  # 从 'reddit_graph.npz' 文件中加载图的邻接矩阵，并转换为COO格式（行和列索引），然后转换为PyTorch张量作为图的边索引（edge_index）。
        row = torch.from_numpy(adj.row).to(torch.long)
        col = torch.from_numpy(adj.col).to(torch.long)
        edge_index = torch.stack([row, col], dim=0)
        edge_index = coalesce(edge_index, num_nodes=x.size(0))  # 来确保边索引没有重复，并调整其形状以匹配节点数量

        data = Data(x=x, edge_index=edge_index, y=y)  # 创建一个 Data 对象，包含节点特征、边索引和标签
        data.train_mask = split == 1  # 根据节点类型（split）设置训练集、验证集和测试集的掩码。
        data.val_mask = split == 2
        data.test_mask = split == 3

        data = data if self.pre_transform is None else self.pre_transform(data)

        self.save([data], self.processed_paths[0])  # 保存处理后的数据到指定路径

        # 这段代码定义了一个用于加载和处理Reddit数据集的类，该数据集包括节点特征、标签和图结构。处理后的数据被保存为PyTorch Geometric兼容的格式，便于后续进行图神经网络模型的训练和评估