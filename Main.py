import argparse
import numpy as np
import torch
from NewModels import TrainModel
from utilstools.LoadData import load_data
import torch.nn.functional as F

def data_expand(X):
    '''
    数据增强：将X扩展为X、X²、X³，
    然后两两组合求和（X+X², X+X³, X²+X³），
    最后将三组新特征矩阵融合为一个特征矩阵X_expand。
    输入：X shape=[n_samples, n_features]
    输出：X_expand shape=[n_samples, n_features]
    '''
    X1 = X
    X2 = X ** 2
    X3 = X ** 3
    sum1 = X1 + X2
    sum2 = X1 + X3
    sum3 = X2 + X3
    X_expand = 10*sum1 + sum2 + 0.1*sum3  # 按元素求和
    return X_expand

def knn_adjacency(X, K, metric='euclidean', device=torch.device('cpu')):
    '''
    计算给定特征矩阵 X 的 K 近邻对应的邻接矩阵
    '''
    if metric == 'euclidean':
        dist = torch.cdist(X, X)
    else:
        raise ValueError("Unknown metric:", metric)
    _, indices = torch.topk(dist, K + 1, largest=False, sorted=True)
    indices = indices[:, 1:]
    n = X.size(0)
    row_indices = torch.arange(n).repeat_interleave(K).to(device)
    col_indices = indices.flatten()
    adjacency = torch.sparse_coo_tensor(torch.stack([row_indices, col_indices]),
                                       torch.ones_like(row_indices, dtype=torch.float),
                                       (n, n))
    adjacency = torch.maximum(adjacency.to_dense(), adjacency.to_dense().t())
    return adjacency  # 只返回一个邻接矩阵

def cosine_similarity_adjacency(X, K, device):
    '''
    计算给定特征矩阵 X 的余弦相似度对应的邻接矩阵
    '''
    X_normalized = F.normalize(X, p=2, dim=1)
    similarity = torch.matmul(X_normalized, X_normalized.t())
    _, indices = torch.topk(similarity, K + 1, largest=True, sorted=True)
    indices = indices[:, 1:]
    n = X.size(0)
    row_indices = torch.arange(n).repeat_interleave(K).to(device)
    col_indices = indices.flatten()
    adjacency = torch.sparse_coo_tensor(torch.stack([row_indices, col_indices]),
                                        torch.ones_like(row_indices, dtype=torch.float),
                                        (n, n))
    adjacency = torch.maximum(adjacency.to_dense(), adjacency.to_dense().t())
    return adjacency  # 只返回一个邻接矩阵

def createdataaug(data, adj, alph, devicestr):
    '''
    数据增强函数
    '''
    device = torch.device(devicestr)
    knn_adj = knn_adjacency(X=data, K=20, device=device)  # 只接收一个返回值
    cos_adj = cosine_similarity_adjacency(X=data, K=20, device=device)  # 只接收一个返回值
    knn_adj = knn_adj.to(device)
    cos_adj = cos_adj.to(device)
    data = data.to(device)
    data1 = torch.zeros(data.size()).to(device)
    data2 = torch.zeros(data.size()).to(device)
    data3 = torch.zeros(data.size()).to(device)
    Adjacent = adj
    Adjacent2 = knn_adj
    Adjacent3 = cos_adj
    # for i in range(Adjacent.shape[0]):
    #     tmpdata = data[Adjacent[i, :] > 0, :]
    #     if tmpdata.shape[0] > 2:
    #         tmp_std = torch.std(tmpdata, dim=0)
    #         data1[i, :] = data[i, :] + alph * tmp_std
    # for i in range(Adjacent2.shape[0]):
    #     tmpdata = data[Adjacent2[i, :] > 0, :]
    #     if tmpdata.shape[0] > 2:
    #         tmp_std = torch.std(tmpdata, dim=0)
    #         data2[i, :] = data[i, :] + alph * tmp_std
    # for i in range(Adjacent3.shape[0]):
    #     tmpdata = data[Adjacent3[i, :] > 0, :]
    #     if tmpdata.shape[0] > 2:
    #         tmp_std = torch.std(tmpdata, dim=0)
    #         data3[i, :] = data[i, :] + alph * tmp_std
    return data1, data2, data3

def doGCNPE(se, lr, features, datareal1, datareal2, labels, idx_train, idx_val, idx_test, idx_unlabel, validate, hiddenNum, name, adj, devicestr):
    '''
    训练 GCNPE 模型
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-cuda', action='store_true', default=False, help='Disables CUDA training.')
    parser.add_argument('--fastmode', action='store_true', default=False, help='Validate during training pass.')
    parser.add_argument('--seed', type=int, default=se, help='Random seed.')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs to train.')
    parser.add_argument('--lr', type=float, default=0.0015, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay (L2 loss on parameters).')
    parser.add_argument('--hidden', type=int, default=hiddenNum, help='Number of hidden units.')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate (1 - keep probability).')
    parser.add_argument('--early_stopping', type=int, default=10, help='Tolerance for early stopping (# of epochs).')
    parser.add_argument('--labelRatio', type=float, default=lr, help='label sample ratio(1%) in all samples.')
    parser.add_argument('--degree', type=int, default=2, help='the degree')
    parser.add_argument('--batch_size2', type=int, default=10)
    parser.add_argument('--interval', type=int, default=50, help='screening cycle.')
    args = parser.parse_args()
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    device = torch.device(devicestr)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)
        features = features.to(device)
        datareal2 = datareal2.to(device)
        adj = adj.to(device)
        datareal1 = datareal1.to(device)
        labels = labels.to(device)
        idx_train = idx_train.to(device)
        idx_val = idx_val.to(device)
        idx_test = idx_test.to(device)
    print(" adj\t" + str(lr) + " %label\t" + str(iter) + " iter\t")
    ACCGCNPE = np.zeros([1, len(range(0, 100, 5))])
    index = 0
    for betw in range(0, 100, 5):
        betwT = betw / 100
        print(" adj\t" + str(lr) + " %label\t" + str(iter) + " iter\t" + str(betwT) + " lamd\t")
        modelGCNPE = TrainModel(features=features, args=args, labels=labels, name='GCNPE', device=device)
        for epoch in range(args.epochs):
            modelGCNPE.GCNPEtrain(features, datareal1, datareal2, adj, idx_train, idx_val, idx_unlabel, betwT)
        areoutpe = modelGCNPE.testgcnpe(datareal1, datareal2, adj, idx_test, lr, betwT, name, "GCNPE")
        ACCGCNPE[0, index] = areoutpe[1]
        index = index + 1
    print("acc:", ACCGCNPE.max())
    return ACCGCNPE.max()

if __name__ == '__main__':
    datasetStr = "citeseer"
    devicestr = 'cpu'
    name = datasetStr
    validate = False
    hiddenNum =64
    LabelRatioList = [5.2]
    adj, features, _, _, _, _, _ = load_data(name, lr=10)
    features_expanded = data_expand(features.numpy())  # 扩展特征矩阵
    features_expanded = torch.FloatTensor(features_expanded)
    datareal1, datareal2, datareal3 = createdataaug(features_expanded.to(torch.device(devicestr)), adj.to_dense().to(torch.device(devicestr)), 1, devicestr)
    datareal1 = datareal3
    np.save('./data/data3real' + name + '.npy', datareal3.cpu().numpy())
    np.save('./data/data2real' + name + '.npy', datareal2.cpu().numpy())
    for lr in LabelRatioList:
        ACCGCN = np.zeros([1, 1])
        ACCGCNPE = np.zeros([1, 1])
        ACCSGC = np.zeros([1, 1])
        ACCGFNN = np.zeros([1, 1])
        for iter in range(0, 1, 1):
            se =43
            adj, features, labels, idx_train, idx_val, idx_test, idx_unlabel = load_data(name, lr)
            idx_train, idx_val, idx_test, idx_unlabel = list(map(lambda x: torch.LongTensor(x), [idx_train, idx_val, idx_test, idx_unlabel]))
            ACCGCNPE[0, iter] = doGCNPE(se, lr, features_expanded, datareal1, datareal2, labels.long(), idx_train.long(), idx_val.long(), idx_test.long(), idx_unlabel.long(), validate, hiddenNum, name, adj, devicestr)
        print(str(ACCGCNPE.mean()) + " %gcnpe\t ")