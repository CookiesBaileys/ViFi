# t-SNE 降维
from matplotlib import pyplot as plt
from sklearn import manifold
#可视化实验函数

def t_SNE(output, dimention):
    # output:待降维的数据
    # dimention：降低到的维度
    tsne = manifold.TSNE(n_components=dimention, init='pca', random_state=0)  # init='pca': 指定初始化方法 random_state=0: 设置随机数生成器的种子
    result = tsne.fit_transform(output)  # 对数据 output 执行 t-SNE 降维。 fit_transform 方法首先拟合模型（即计算降维所需的参数），然后将数据转换到新的低维空间中
    return result  # 结果存储在 result 变量中，它是一个二维数组，其中每一行代表降维后的数据点，每一列代表一个新的特征

# Visualization with visdom
def Visualization(result, labels):  # 函数用于可视化降维后的数据点，并根据其标签为它们着色
    # #可视化
    color = ['#F0F8FF', 'green', 'b', 'r', '#7FFFD4', '#FFC0CB', '#00022e']  # 这行代码定义了一个颜色列表，用于根据数据点的标签为它们着色。颜色列表中的每种颜色都对应一个标签。
    for index, item in enumerate(result):  # 遍历 result 中的每个数据点，并使用 plt.scatter 函数在二维平面上绘制它们
        plt.scatter(item[0], item[1], c=color[labels[index]])  # item[0] 和 item[1] 分别是数据点的 x 和 y 坐标 c=color[labels[index]] 指定了数据点的颜色，颜色根据 labels[index] 的值从 color 列表中选择
        # 140,28,21,14
    plt.savefig('Cora140GCN.eps', dpi=600, format='eps')  # 函数用于将绘制的图形保存到文件中。这里指定了文件名 'Cora140GCN.eps'，分辨率 dpi=600，以及文件格式 'eps'
    plt.show()  # 在屏幕上显示绘制的图形。


