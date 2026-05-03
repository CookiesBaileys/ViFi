import math

import torch

from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
##这个函数为GCN的卷积层定义
class GraphConvolution(Module):
    """
    Simple GCN layer, similar to https://arxiv.org/abs/1609.02907
    """

    def __init__(self, in_features, out_features, bias=True):
        # 初始化函数，设置输入特征数、输出特征数和偏置
        super(GraphConvolution, self).__init__()
        # 调用父类的初始化函数
        self.in_features = in_features
        # 设置输入特征数
        self.out_features = out_features
        # 设置输出特征数
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        # 初始化权重参数
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        # 如果有偏置，则初始化偏置参数
        else:
            self.register_parameter('bias', None)
        # 如果没有偏置，则注册一个空参数
        self.reset_parameters()
        # 调用重置参数函数

    def reset_parameters(self):  # 初始化神经网络层的权重和偏置参数
        stdv = 1. / math.sqrt(self.weight.size(1))  # 这行代码计算了一个标准差值stdv，用于初始化权重和偏置。这里，self.weight.size(1)返回权重矩阵的第二维的大小（通常是特征的数量或输出的维度）。然后，取这个值的平方根的倒数作为标准差。这种初始化方法通常被称为Xavier初始化或Glorot初始化，它有助于保持输入和输出的方差一致，从而有助于避免梯度消失或爆炸的问题。
        self.weight.data.uniform_(-stdv, stdv)  # 初始化权重
        if self.bias is not None:  # 初始化偏置
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):  # 定义了一个神经网络层（或可能是一个自定义的神经网络模块）的forward方法，该方法是在PyTorch中定义模型前向传播逻辑的标准方式
        support = torch.mm(input, self.weight)  # support可以被视为输入特征经过线性变换后的结果，或者称为支持特征
        output = torch.spmm(adj, support)  # 邻接矩阵与支持特征的乘法 根据图的连接结构聚合节点的特征
        if self.bias is not None:  # 添加偏置（可选）
            return output + self.bias
        else:
            return output

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'
