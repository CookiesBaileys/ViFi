import torch
from torch import optim
import torch.nn.functional as F

from modeltools import GCN, GCNPE
from utilstools.utils2 import accuracy
#PAGCN(GCNPE)的模型封装
class TrainModel:  # 初始化一个训练模型的相关设置
    def __init__(self, features, args, labels, name='GCN',device=torch.device("cpu")):  # 类的构造函数，当创建 TrainModel 类的实例时，会自动调用此函数。函数接收多个参数，包括特征数据 features、参数集合 args（通常是一个包含各种训练参数的对象，如隐藏层大小、学习率等）、标签数据 labels、模型名称 name（默认为 'GCN'），以及设备 device（默认为 CPU
        if name == 'GCN':
            model = GCN(nfeat=features.shape[1],  # 模型的初始化包括设置输入特征的数量、隐藏层的大小
                        nhid=args.hidden,
                        nclass=int(labels.max().item()) + 1,  # 输出类别的数量（通过 labels.max().item() + 1 计算得到，因为标签通常是从 0 开始的整数，所以需要加 1 来得到类别总数）
                        dropout=args.dropout).to(device=device)
            optimizer = optim.Adam(model.parameters(),  # 为每个模型初始化一个 Adam 优化器，该优化器将用于在训练过程中更新模型的权重
                                   lr=args.lr, weight_decay=args.weight_decay)
        if name == 'GCNPE':
            model = GCNPE(nfeat=features.shape[1],
                        nhid=args.hidden,
                        nclass=int(labels.max().item()) + 1,
                        dropout=args.dropout).to(device=device)
            optimizer = optim.Adam(model.parameters(),
                                   lr=args.lr, weight_decay=args.weight_decay)
        if name == 'GCNPE_mean':
            model = GCNPE(nfeat=features.shape[1],
                        nhid=args.hidden,
                        nclass=int(labels.max().item()) + 1,
                        dropout=args.dropout).to(device=device)
            optimizer = optim.Adam(model.parameters(),
                                   lr=args.lr, weight_decay=args.weight_decay)
        self.model = model
        self.optimizer = optimizer
        self.features = features
        self.args = args
        self.labels = labels
        # 保存为实例变量，以便在类的其他方法中使用


    def GCNPEtrain(self, data, datarea1,datareal2,Adj, idx_train,idx_val,idx_unlabel,lamd=0.5):
        # input = (data, datarea1,datareal2,Adj,)
        # flops, params = profile(self.model,input)
        #
        # print(f"FLOPs: {flops}")
        # print(f"Computation (in Million): {flops / 1e6}")
        self.model.train()  # 将模型设置为训练模式
        # 初始化梯度函数
        self.optimizer.zero_grad()  # 清除（归零）之前步骤中累积的梯度。这是进行新梯度计算之前的必要步骤，以防止梯度累积。

        outputs,output=self.model(data, datarea1,datareal2,Adj)  # 前向传播

        # 负对数似然损失
        loss_xy = F.nll_loss(output[idx_train], self.labels[idx_train].long())

        outputrealnode = self.model.projection_node(outputs[0][idx_unlabel])
        output2realnode = self.model.projection_node(outputs[1][idx_unlabel])
        output3realnode = self.model.projection_node(outputs[2][idx_unlabel])
        # 多向性损失
        loss_ncl2 = F.mse_loss(outputrealnode, output2realnode)
        # 多向性损失
        loss_ncl3 = F.mse_loss(outputrealnode, output3realnode)
        # 多向性损失
        loss_ncl4 = F.mse_loss(output2realnode, output3realnode)
        loss_constract = loss_ncl4

        loss_train = (1-lamd)*loss_xy+lamd*loss_constract
        # loss_train=loss_xy

        # 梯度下降
        loss_train.backward()
        # 参数优化
        self.optimizer.step()

        #   for val
        # 关闭参数调整过程，单纯的展示目前训练结果
        self.model.eval()
        _,output= self.model(data,datarea1,datareal2,Adj)

        # print(len(output[0]))
        loss_val = F.nll_loss(output[idx_val], self.labels[idx_val])

    def GCNPEtrain_loss(self, data, datarea1,datareal2,Adj, idx_train,idx_val,idx_unlabel,lamd=0.5):
        self.model.train()
        # 初始化梯度函数
        self.optimizer.zero_grad()

        outputs,output=self.model(data, datarea1,datareal2,Adj)

        loss_xy = F.nll_loss(output[idx_train], self.labels[idx_train].long())

        # outputrealnode = self.model.projection_node(outputs[0][idx_unlabel])
        # output2realnode = self.model.projection_node(outputs[1][idx_unlabel])
        # output3realnode = self.model.projection_node(outputs[2][idx_unlabel])
        # # 多向性损失
        # loss_ncl2 = F.mse_loss(outputrealnode, output2realnode)
        # # 多向性损失
        # loss_ncl3 = F.mse_loss(outputrealnode, output3realnode)
        # # 多向性损失
        # loss_ncl4 = F.mse_loss(output2realnode, output3realnode)
        # loss_constract = (loss_ncl2+loss_ncl3)/loss_ncl4

        loss_train = loss_xy
        # loss_train=loss_xy

        # 梯度下降
        loss_train.backward()
        # 参数优化
        self.optimizer.step()

        #   for val
        # 关闭参数调整过程，单纯的展示目前训练结果
        self.model.eval()
        _,output= self.model(data,datarea1,datareal2,Adj)
        # print(len(output[0]))
        loss_val = F.nll_loss(output[idx_val], self.labels[idx_val])

    def origintrain(self, data, Adj, idx_train,idx_val):
        self.model.train()
        # 初始化梯度函数
        self.optimizer.zero_grad()

        output = self.model(data, Adj)


        loss_xy = F.nll_loss(output[idx_train], self.labels[idx_train])

        loss_train = loss_xy
        # 梯度下降
        loss_train.backward()
        # 参数优化
        self.optimizer.step()

        #   for val
        # 关闭参数调整过程，单纯的展示目前训练结果
        self.model.eval()
        output = self.model(data, Adj)
        # print(len(output[0]))
        loss_val = F.nll_loss(output[idx_val], self.labels[idx_val])


    def test(self,adj,adjtensor,idx_test,data1,data2,data3,data4,savename):
        self.model.eval()
        output = self.model(data1,data2,data3,data4,adj, adjtensor)  # 模型前向传播 这行代码通过模型传递输入数据（data1, data2, data3, data4）和图的邻接信息（adj, adjtensor），并接收输出
        areout = output[1]   # 这行代码提取第二个元素（索引为1的元素）作为areout
        loss_test = F.nll_loss(areout[idx_test], self.labels[idx_test])  # 使用负对数似然损失（F.nll_loss）计算测试集上指定索引（idx_test）的预测损失
        acc_test = accuracy(areout[idx_test], self.labels[idx_test])  # 计算测试准确率
        print(savename+"Test set results:", "loss= {:.4f}".format(loss_test.item()),
              "accuracy= {:.4f}".format(acc_test.item()))  # 打印测试集的结果，包括损失和准确率
        return areout

    def test2(self,adjtensor,idx_test,data1,data2,data3,data4,savename):
        self.model.eval()
        output = self.model(data1,data2,data3,data4, adjtensor)
        areout = output[1]
        loss_test = F.nll_loss(areout[idx_test], self.labels[idx_test])
        acc_test = accuracy(areout[idx_test], self.labels[idx_test])

        print(savename+"Test set results:", "loss= {:.4f}".format(loss_test.item()),
              "accuracy= {:.4f}".format(acc_test.item()))
        return areout

    def testorigin(self,adjtensor,idx_test,K,lamd,name,savename):
        self.model.eval()
        output = self.model(self.features, adjtensor,self.labels)
        loss_test = F.nll_loss(output[idx_test], self.labels[idx_test])
        acc_test = accuracy(output[idx_test], self.labels[idx_test])
        preds = output[idx_test].max(1)[1].type_as(self.labels[idx_test])
        print(savename+"Test set results:", "loss= {:.4f}".format(loss_test.item()),
              "accuracy= {:.4f}".format(acc_test.item()))
        return preds,acc_test


    def testgcnpe(self,data1real,data2real,adjtensor,idx_test,K,lamd,name,savename):
        self.model.eval()
        _,output= self.model(self.features,data1real,data2real,adjtensor, self.labels)
        loss_test = F.nll_loss(output[idx_test], self.labels[idx_test])
        acc_test = accuracy(output[idx_test], self.labels[idx_test])
        preds = output[idx_test].max(1)[1].type_as(self.labels[idx_test])
        print(savename+"Test set results:", "loss= {:.4f}".format(loss_test.item()),
              "accuracy= {:.4f}".format(acc_test.item()))
        return preds,acc_test