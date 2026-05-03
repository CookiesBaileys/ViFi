import numpy as np
import scipy.sparse as sp
import torch
# 这个函数为取K近邻函数,基于高斯核函数

def myKNN(S, k, sigma=1.0):  # 一个二维数组（或列表的列表），其中S[i]包含了点i到所有其他点的距离（或相似度度量）。k指定了近邻的数量。sigma：高斯核的标准差，用于控制相似度随距离衰减的速度，默认值为1.0。
    # 初始化邻接矩阵
    N = len(S)  # 计算点的总数
    A = np.zeros((N,N))  # 创建一个N x N的零矩阵A，用于存储最终的加权邻接矩阵。
    # 计算加权邻接矩阵
    for i in range(N):
        dist_with_index = zip(S[i], range(N))  # 将点i到所有其他点的距离和这些点的索引打包成一个元组的列表
        dist_with_index = sorted(dist_with_index, key=lambda x:x[0])  # 根据距离（元组的第一个元素）对这些元组进行排序
        neighbours_id = [dist_with_index[m][1] for m in range(k+1)] # xi's k nearest neighbours 提取距离点i最近的k+1个点的索引（包括点i自身，如果它是最接近的之一）。

        # 填充邻接矩阵
        for j in neighbours_id:  # xj is xi's neighbour
            A[i][j] = np.exp(-S[i][j]/2/sigma/sigma)  # 使用高斯核函数计算点i和点j之间的相似度，并存储在矩阵A的相应位置
            A[j][i] = A[i][j]  # mutually  由于相似度是相互的，所以将矩阵A的对称位置也设置为相同的值
            if i == j:
                A[j][i] = A[i][j] = 0  # 如果i和j是同一个点，则将它们的相似度设置为0
    return A  # 返回计算好的加权邻接矩阵A


def myKNNBoolean(S, k, sigma=1.0):
    N = len(S)
    A = np.zeros((N,N))
    # 构建二进制邻接矩阵
    for i in range(N):
        A[i][i]=1  # 将矩阵A的对角线元素设置为1，表示每个点与其自身相连
        # 生成索引
        dist_with_index = zip(S[i], range(N))
        # 按照元组第一个元素排序  生成距离与索引的元组列表，并对其进行排序，以找到点i的k个最近邻
        dist_with_index = sorted(dist_with_index, key=lambda x:x[0])

        neighbours_id = [dist_with_index[m][1] for m in range(k+1)] # xi's k nearest neighbours
        # 循环遍历这些近邻的索引，并将矩阵A中对应的位置设置为1，表示点i与点j相连。
        for j in neighbours_id: # xj is xi's neighbour

            A[i][j] = 1  # 由于相似度（或连接）是相互的，所以也将矩阵A的对称位置设置为1
            A[j][i] = A[i][j] # mutually
            # if i == j:
            #     A[j][i] = A[i][j] = 0
    # 构建字典表示
    dictA={}
    for i in range(N):
        j_list = []
        for j in range(N):
            if A[i][j] > 0:
                j_list.append(j)
        dictA.update({i:j_list})
    return A,dictA

    # 初始化一个空字典dictA。
    # 循环遍历矩阵A的每一行（或每个点），并找出与该点相连的所有其他点的索引。
    # 将这些索引存储在一个列表中，并将该列表与对应的点索引一起作为键值对添加到字典dictA中。

    # 上一段代码返回了一个加权邻接矩阵A，其中元素的值表示点之间的相似度。这段代码返回了一个二进制邻接矩阵A和一个字典dictA，其中矩阵A的元素只有0和1，表示点之间是否相连；字典dictA则提供了另一种更直观的表示方式，列出了每个点与其相连的所有点的索引。

            