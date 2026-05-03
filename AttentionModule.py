import torch
from torch import nn

#这个函数为注意力函数
class Attention(nn.Module):
    def __init__(self, in_size, hidden_size=64):  # 构造函数，它接受两个参数：in_size 和 hidden_size。in_size 表示输入特征的大小（或维度），而 hidden_size 是一个可选参数，默认为 64，表示隐藏层的大小（或维度）。
        super(Attention, self).__init__()  # 调用父类构造函数

        self.project = nn.Sequential(  # 定义了一个名为 project 的顺序模型（nn.Sequential），它包含三个子层：
            nn.Linear(in_size, hidden_size),  # 线性层（或全连接层），它将输入特征从 in_size 维映射到 hidden_size 维。
            nn.Tanh(),  # 激活函数层，它应用双曲正切（tanh）激活函数。用于引入非线性
            nn.Linear(hidden_size, 1, bias=False)  # 这是另一个线性层，它将隐藏层特征从 hidden_size 维映射到 1 维
        )

    def forward(self, z):  # 定义数据如何通过网络层进行前向传播
        w = self.project(z)  # 投影 输入 z 通过一个名为 project 的方法或层进行变换，得到输出 w
        beta = torch.softmax(w, dim=1)  # Softmax 计算  dim=1 意味着对每个样本（假设 z 的第二维是样本的特征或类别维度）的分数进行归一化，使得每个样本的输出 beta 是一个概率分布，其所有元素之和为1。

        return (beta * z).sum(1), beta  # 实际上是在计算一个加权平均，其中 beta 中的每个元素决定了相应 z 中的元素对最终输出的贡献程度。
