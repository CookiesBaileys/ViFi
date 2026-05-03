import math

import numpy as np
import scipy.sparse as sp
import torch

# 旨在加载一个名为DBLP的数据集（通常用于学术图谱分析），并从中分离出训练集、验证集、测试集以及未标记的数据索引
def load_DBLPdataset(file_name,lr):  # file_name（数据集文件的名称）和lr（标签比率，表示用于训练的数据占总数据的百分比）
    """Load a graph from a Numpy binary file.

    Parameters
    ----------
    file_name : str
        Name of the file to load.

    Returns
    -------
    graph : dict
        Dictionary that contains:
            * 'A' : The adjacency matrix in sparse matrix format
            * 'X' : The attribute matrix in sparse matrix format
            * 'z' : The ground truth class labels
            * Further dictionaries mapping node, class and attribute IDs

    """
    # 文件名处理
    if not file_name.endswith('.npz'):
        file_name += '.npz'
    # 加载数据
    with np.load(file_name, allow_pickle = True) as loader:
        # 将加载的数据转换为字典形式，并从中提取邻接矩阵A、属性矩阵X和标签z
        loader = dict(loader)
        A = sp.csr_matrix((loader['adj_data'], loader['adj_indices'],
                           loader['adj_indptr']), shape=loader['adj_shape'])

        X = sp.csr_matrix((loader['attr_data'], loader['attr_indices'],
                           loader['attr_indptr']), shape=loader['attr_shape'])

        z = loader.get('labels')

        no_class = set(z)  # 创建一个集合，包含所有唯一的标签（类别）

        idx = np.arange(len(z))  # 生成一个索引数组，用于随机打乱数据

        labels = torch.LongTensor(z)  # 将标签转换为PyTorch的长整型张量。
        np.random.shuffle(idx)  # 随机打乱索引数组
        idx = np.arange(len(labels))
        # 去掉离群点15个
        empetySet = []
        idx = list(set(idx).difference(empetySet))




        #  重复了!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        np.random.shuffle(idx)

        # print(idx)
        labelRatio=lr  # 根据标签比率lr计算每个类别的训练样本数量
        train_size = math.ceil(len(labels) * labelRatio / 100 / len(no_class))
        #print(math.ceil(len(labels) * labelRatio / 100 / len(no_class)))

        train_size = [train_size for i in range(len(no_class))]

        idx_train = []
        count = [0 for i in range(len(no_class))]
        label_each_class = train_size
        next = 0


        for i in idx:  # 通过迭代索引数组idx，为每个类别选择相应数量的训练样本，并存储在idx_train中
            if count == label_each_class:
                break
            next += 1
            for j in range(len(no_class)):

                if j== labels[i] and count[j] < label_each_class[j]:
                    idx_train.append(i)
                    count[j] += 1

        idx_val = idx[next:next + 500]  # 验证集索引，这里简单地选取了打乱后的索引中的接下来500个。

        test_size = 1000  # 测试集索引
        idx_test = idx[-test_size:] if test_size else idx[next:]


        idx_unlabel = list(set(idx).difference(set(idx_train)))  # 未标记数据的索引，即不在训练集中的索引。

        # graph = {
        #     'A': A,
        #     'X': X,
        #     'z': z
        # }

        # idx_to_node = loader.get('idx_to_node')
        # if idx_to_node:
        #     idx_to_node = idx_to_node.tolist()
        #     graph['idx_to_node'] = idx_to_node
        #
        # idx_to_attr = loader.get('idx_to_attr')
        # if idx_to_attr:
        #     idx_to_attr = idx_to_attr.tolist()
        #     graph['idx_to_attr'] = idx_to_attr
        #
        # idx_to_class = loader.get('idx_to_class')
        # if idx_to_class:
        #     idx_to_class = idx_to_class.tolist()
        #     graph['idx_to_class'] = idx_to_class

        return X,A, labels, idx_train, idx_val, idx_test,idx_unlabel

# g = load_dataset('data/DBLP.npz')
# A, X, z = g['A'], g['X'], g['z']
# 1