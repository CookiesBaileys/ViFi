import torch.nn as nn

from AttentionModule import Attention
# from Visualization import t_SNE, Visualization
from layertools import GraphConvolution
import torch
import torch.nn.functional as F

#PAGCN(GCNPE)的模型定义

#GCN网络模型
class GCNPE(nn.Module):
    #初始化操作
    def __init__(self, nfeat, nhid, nclass,dropout,tau: float = 0.4):
        super(GCNPE, self).__init__()

        # 定义第一个图卷积层，输入特征数为nfeat，输出特征数为nhid
        self.gc1 = GraphConvolution(nfeat, nhid)
        # 定义第二个图卷积层，输入特征数为nhid，输出特征数为nclass
        self.gc2 = GraphConvolution(nhid, nclass)
        # 定义dropout层，用于防止过拟合
        self.dropout = dropout

        # 定义注意力机制层，输入特征数为nclass
        self.attention = Attention(nclass)

        # self.fc1 = torch.nn.Linear(nclass, 64)
        # self.fc2 = torch.nn.Linear(64,nfeat)

        # 定义第一个线性层，输入特征数为nclass，输出特征数为64
        self.fc11 = torch.nn.Linear(nclass, 64)  # 线性层是最基本的神经网络层之一，它对输入数据进行线性变换
        # 定义第二个线性层，输入特征数为64，输出特征数为nclass
        self.fc22 = torch.nn.Linear(64,nclass)
        # 定义tau参数，用于注意力机制
        self.tau=tau

    #前向传播
    def forward(self, x, datareal1, datareal2,adj,labels=[]):
        # 定义输出列表
        outputs=[]
        # 对输入x进行第一层图卷积，并使用ReLU激活函数
        x = F.relu(self.gc1(x, adj))
        # 对x进行dropout操作
        x = F.dropout(x, self.dropout, training=self.training)
        # 对x进行第二层图卷积，并使用log_softmax激活函数
        output1 = F.log_softmax(self.gc2(x, adj), dim=1)

        # 对datareal1进行第一层图卷积，并使用ReLU激活函数
        datareal1 = F.relu(self.gc1(datareal1, adj))
        # 对datareal1进行dropout操作
        datareal1 = F.dropout(datareal1, self.dropout, training=self.training)
        # 对datareal1进行第二层图卷积，并使用log_softmax激活函数
        output2 = F.log_softmax(self.gc2(datareal1, adj), dim=1)

        # 对datareal2进行第一层图卷积，并使用ReLU激活函数
        datareal2 = F.relu(self.gc1(datareal2, adj))
        # 对datareal2进行dropout操作
        datareal2 = F.dropout(datareal2, self.dropout, training=self.training)
        # 对datareal2进行第二层图卷积，并使用log_softmax激活函数
        output3 = F.log_softmax(self.gc2(datareal2, adj), dim=1)

        # # 对output1进行投影操作
        # output1 = self.projection(output1)
        # # 对output2进行投影操作
        # output2 = self.projection(output2)
        # # 对output3进行投影操作
        # output3 = self.projection(output3)


        # 将output1、output2、output3堆叠在一起
        outputs.append(output1)
        outputs.append(output2)
        outputs.append(output3)


        # 将堆叠后的输出作为输入，进行注意力机制操作
        attinputs = torch.stack(outputs, dim=1)
        tmpoutput , att = self.attention(attinputs)
        #可视化
        # if labels!=[]:
        #     output = tmpoutput.cpu().detach().numpy()
        #     labels = labels.cpu().detach().numpy()
        #
        #     result = t_SNE(output, 2)
        #     Visualization(result, labels)

        # 对注意力机制后的输出进行log_softmax激活函数
        finaloutput = F.log_softmax(tmpoutput, dim=1)


        return outputs,finaloutput

    # # 定义投影操作
    # def projection(self, z: torch.Tensor) -> torch.Tensor:
    #     # 对z进行第一层全连接层，并使用ELU激活函数
    #     z = F.elu(self.fc1(z))
    #     # 对z进行第二层全连接层
    #     return self.fc2(z)
    # 定义节点投影操作
    def projection_node(self, z: torch.Tensor) -> torch.Tensor:
        # 对z进行第一层全连接层，并使用ELU激活函数
        z = F.elu(self.fc11(z))
        # 对z进行第二层全连接层
        return self.fc22(z)

class GCNPE_mean(nn.Module):
    #初始化操作
    def __init__(self, nfeat, nhid, nclass,dropout,tau: float = 0.9):
        super(GCNPE_mean, self).__init__()

        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nclass)
        self.dropout = dropout

        # self.attention = Attention(nclass)
        #
        # self.fc1 = torch.nn.Linear(nclass, 64)
        # self.fc2 = torch.nn.Linear(64,nfeat)

        self.fc11 = torch.nn.Linear(nclass, 64)
        self.fc22 = torch.nn.Linear(64,nclass)
        self.tau=tau

    #前向传播
    def forward(self, x, datareal1, datareal2,adj):
        outputs=[]
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        output1 = F.log_softmax(self.gc2(x, adj))

        datareal1 = F.relu(self.gc1(datareal1, adj))
        datareal1 = F.dropout(datareal1, self.dropout, training=self.training)
        output2 = F.log_softmax(self.gc2(datareal1, adj))

        datareal2 = F.relu(self.gc1(datareal2, adj))
        datareal2 = F.dropout(datareal2, self.dropout, training=self.training)
        output3 = F.log_softmax(self.gc2(datareal2, adj))

        # output1 = self.projection(output1)
        # output2 = self.projection(output2)
        # output3 = self.projection(output3)


        # outputs.append(output1)
        outputs.append(output1)
        outputs.append(output2)
        outputs.append(output3)


        # outputs.append(negoutput1)
        # outputs.append(negoutput2)
        # attinputs = torch.stack(outputs, dim=1)
        # tmpoutput , att = self.attention(attinputs)
        # finaloutput = F.log_softmax(tmpoutput, dim=1)
        finaloutput=torch.mean(torch.stack(outputs[0:3]), dim=0, keepdim=True)



        return outputs,finaloutput

    def projection(self, z: torch.Tensor) -> torch.Tensor:  # 以实现数据的特征提取或降维/升维操作。
        # 对输入的z进行线性变换，并使用ELU激活函数
        z = F.elu(self.fc1(z))
        # 对变换后的z进行第二次线性变换
        return self.fc2(z)
    def projection_node(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc11(z))
        return self.fc22(z)

#GCN网络模型
class GCN(nn.Module):
    #初始化操作
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GCN, self).__init__()

        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nclass)
        self.dropout = dropout

    #前向传播
    def forward(self, x, adj, labels=[]):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        #可视化
        # if labels!=[]:
        #     output = x.cpu().detach().numpy()
        #     labels = labels.cpu().detach().numpy()
        #
        #     result = t_SNE(output, 2)
        #     Visualization(result, labels)
        return F.log_softmax(x, dim=1)