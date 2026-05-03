from matplotlib import pyplot as plt
from itertools import cycle, islice
import numpy as np
#这个函数为聚类可视化函数
# 用于比较和可视化两种聚类算法（谱聚类 Spectral Clustering 和 K-means 聚类）的结果
def plot(X, y_sp, y_km):  # X 是一个二维数组，包含数据点的坐标 y_sp 是一个一维数组，包含使用谱聚类算法为每个数据点分配的聚类标签。y_km 是一个一维数组，包含使用 K-means 聚类算法为每个数据点分配的聚类标签。
    # 创建了一个颜色数组 colors，用于区分不同的聚类.它使用 cycle 函数来循环一组预定义的颜色，并通过 islice 截取足够数量的颜色（基于 y_km 中的最大标签值加1，以确保有足够的颜色用于所有聚类）
    colors = np.array(list(islice(cycle(['#377eb8', '#ff7f00', '#4daf4a',
                                                '#f781bf', '#a65628', '#984ea3',
                                                '#999999', '#e41a1c', '#dede00']),
                                        int(max(y_km) + 1))))
    # 绘制谱聚类结果
    plt.subplot(121)
    plt.scatter(X[:,0], X[:,1], s=10, color=colors[y_sp])
    plt.title("Spectral Clustering")
    # 绘制 K-means 聚类结果
    plt.subplot(122)
    plt.scatter(X[:,0], X[:,1], s=10, color=colors[y_km])
    plt.title("Kmeans Clustering")
    # plt.show() 保存图像
    plt.savefig("../figures/spectral_clustering.png")