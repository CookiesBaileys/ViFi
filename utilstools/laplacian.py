import numpy as np
# 用于计算给定邻接矩阵的归一化拉普拉斯矩阵
def calLaplacianMatrix(adjacentMatrix):

    # compute the Degree Matrix: D=sum(A)
    degreeMatrix = np.sum(adjacentMatrix, axis=1)
    # 计算度矩阵D，它是通过对邻接矩阵A的每一行求和得到的。度矩阵是一个对角矩阵，其对角线上的元素表示图中每个节点的度（即与该节点相连的边的数量）

    # print degreeMatrix

    # compute the Laplacian Matrix: L=D-A  根据度矩阵D和邻接矩阵A计算拉普拉斯矩阵L。拉普拉斯矩阵的定义为L = D - A
    laplacianMatrix = np.diag(degreeMatrix) - adjacentMatrix

    # print laplacianMatrix

    # normailze
    # D^(-1/2) L D^(-1/2)
    sqrtDegreeMatrix = np.diag(1.0 / (degreeMatrix ** (0.5)))  # 这是通过对度矩阵的对角线元素求平方根，然后取倒数，再将这些值放在对角矩阵的对角线上得到的。
    return np.dot(np.dot(sqrtDegreeMatrix, laplacianMatrix), sqrtDegreeMatrix)