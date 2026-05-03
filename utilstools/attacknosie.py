import random

import torch
# 这个函数为噪声实验函数，鲁棒性实验还包括低标标签率，可在Main函数中调节

# 随机减边，在读取数据操作时加入（这里的“噪声”指的是随机选择一定比例的节点，并将这些节点与图中其他节点的连接全部移除，即将这些节点变为孤立节点）
def inject_adjnosie(graph,r):  # graph：这是一个图的表示，采用邻接表的形式。r：这是一个浮点数，表示要注入噪声的比例
    ran = random.sample(range(0, len(graph)), int(len(graph)*r))  # 使用 random.sample 函数从 0 到 len(graph)-1 的范围内随机选择 int(len(graph)*r) 个不重复的整数。这些整数代表被选为噪声的节点的索引。
    # 移除噪声节点的连接
    for i in ran:
        tmp = graph[i]  # 对于每一个被选为噪声的节点 i，首先保存其邻接节点列表到 tmp
        for jj in tmp:  # 遍历 tmp 中的每一个节点 jj
            graph[jj].remove(i)  # 并从 jj 的邻接节点列表中移除 i。这一步确保了双向连接的断开
        graph[i]=[]  # 将节点 i 的邻接节点列表置为空列表 []，使其成为孤立节点。
    return graph  # 函数返回修改后的图，其中指定比例的节点已被孤立。

#随机生成边，在读取数据是操作
def inject_adjnosie2(graph,r):
    ran = random.sample(range(0, len(graph)), int(len(graph)*r))  # 随机选择 int(len(graph)*r) 个不重复的整数作为噪声节点的索引。
    # 移除噪声节点的连接
    for i in ran:
        tmp = graph[i]
        for j in range(len(tmp)):
            graph[tmp[j]].remove(i)
        # 重新为噪声节点分配连接
        graph[i] = random.sample(range(0, len(graph)), random.randint(0,int(len(graph)*r)))  # 为噪声节点 i 重新分配一个邻接节点列表。这个列表的长度是随机的，介于 0 和 int(len(graph)*r) 之间。
        # 注意：这里重新分配的邻接节点可能是之前已经与 i 断开连接的节点，也可能是 i 原本没有连接的节点

        # 确保双向连接
        for jj in range(len(graph[i])):  # 遍历噪声节点 i 的新邻接节点列表。
            if i not in graph[graph[i][jj]]:  # 对于每一个新邻接节点 graph[i][jj]，检查 i 是否已经在 graph[i][jj] 的邻接节点列表中。
               graph[graph[i][jj]].append(i)  # 如果不在，则将 i 添加到 graph[i][jj] 的邻接节点列表中，以确保双向连接
    return graph

#随机掩盖特征节点，在读取数据后操作
def drop_feature(x, drop_prob):  # 以一定的概率随机地将输入张量 x 中的特征（或称为维度、列）置零
    # 生成随机掩码
   drop_mask = torch.empty(  # 设置空张量
        (x.size(1), ),
        dtype=torch.float32,
        device=x.device).uniform_(0, 1) < drop_prob  # .uniform_(0, 1)：将空张量填充为 [0, 1) 区间内的均匀分布随机数。< drop_prob：对每个随机数应用阈值 drop_prob，生成一个布尔型掩码。掩码中的 True 表示对应特征应被置零
    # 复制输入张量并应用掩码
   x = x.clone()  # 复制输入张量 x，以避免修改原始数据
   x[:, drop_mask] = 0  # 使用布尔掩码 drop_mask 来选择 x 中的特定特征，并将这些特征的值置为零。
   return x  # 返回修改后的张量，其中部分特征已被置零

#节点特征噪声得到注入，在读取数据后操作
def attack_feature(features, noise_level=0.1):  # 对给定的特征应用噪声攻击
    # 生成符合正态分布的噪声
    noise = torch.randn(features.shape) * noise_level  # noise_level这个参数控制添加到特征上的噪声的大小。噪声级别越高，对原始数据的改变就越大。

    # 对节点特征应用噪声攻击
    attacked_features = features + noise
    return attacked_features  # 函数返回被添加噪声后的特征，这些特征可以用于评估模型在对抗性攻击下的表现

