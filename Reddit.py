

import torch
import torch.nn.functional as F
from tqdm import tqdm


from torch_geometric.nn import SAGEConv


class SAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        x = self.convs[0](x, edge_index)
        x = x.relu_()
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.softmax(self.convs[1](x, edge_index))
        return x

    @torch.no_grad()
    def inference(self, x_all, subgraph_loader):
        pbar = tqdm(total=len(subgraph_loader.dataset) * len(self.convs))  # 创建一个进度条 pbar，用于跟踪推理过程的进度 subgraph_loader.dataset 表示数据集中的子图数量（或批次数量），self.convs 是一个包含多个图卷积层的列表。
        pbar.set_description('Evaluating')  # 表明当前正在进行评估或推理过程

        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch:
        for i, conv in enumerate(self.convs):  # 使用一个 for 循环遍历 self.convs 中的每个图卷积层 conv。
            xs = []  # 对于每个卷积层，初始化一个空列表 xs 用于存储该层计算出的节点表示
            for batch in subgraph_loader:  # 循环遍历 subgraph_loader 中的每个子图
                x = x_all[batch.n_id.to(x_all.device)].to(device)  # 对于每个子图，首先根据子图中的节点ID（batch.n_id）从全局节点表示 x_all 中选择相应的节点表示，并将其移动到正确的设备（如GPU）上
                x = conv(x, batch.edge_index.to(device))  # 然后，使用当前的图卷积层 conv 和子图的边索引 batch.edge_index 计算更新后的节点表示
                if i < len(self.convs) - 1:  # 如果当前层不是最后一层，则对更新后的节点表示应用ReLU激活函数
                    x = x.relu_()
                xs.append(x[:batch.batch_size].cpu())  # 将更新后的节点表示（仅对于当前批次中的节点）添加到列表 xs 中，并将其移动到CPU上
                pbar.update(batch.batch_size)   # 更新进度条，以反映当前处理的节点数量。
            x_all = torch.cat(xs, dim=0)  # 在处理完所有子图和所有卷积层后，使用 torch.cat(xs, dim=0) 将所有批次的节点表示合并成一个完整的节点表示矩阵 x_all
        pbar.close()  # 关闭进度条
        return x_all

# 这个方法通过迭代处理图的子图和使用多个图卷积层来逐层计算节点的表示。这种方法特别适用于大型图，因为它允许模型在内存限制下有效地处理图数据。


# model = SAGE(dataset.num_features, 256, dataset.num_classes).to(device)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
#
#
# def train(epoch):
#     model.train()
#
#     pbar = tqdm(total=int(len(train_loader.dataset)))
#     pbar.set_description(f'Epoch {epoch:02d}')
#
#     total_loss = total_correct = total_examples = 0
#     for batch in train_loader:
#         optimizer.zero_grad()
#         y = batch.y[:batch.batch_size]
#         y_hat = model(batch.x, batch.edge_index.to(device))[:batch.batch_size]
#         loss = F.cross_entropy(y_hat, y)
#         loss.backward()
#         optimizer.step()
#
#         total_loss += float(loss) * batch.batch_size
#         total_correct += int((y_hat.argmax(dim=-1) == y).sum())
#         total_examples += batch.batch_size
#         pbar.update(batch.batch_size)
#     pbar.close()
#
#     return total_loss / total_examples, total_correct / total_examples
#
#
# @torch.no_grad()
# def test():
#     model.eval()
#     y_hat = model.inference(data.x, subgraph_loader).argmax(dim=-1)
#     y = data.y.to(y_hat.device)
#
#     accs = []
#     for mask in [data.train_mask, data.val_mask, data.test_mask]:
#         accs.append(int((y_hat[mask] == y[mask]).sum()) / int(mask.sum()))
#     return accs
#
#
# times = []
# for epoch in range(1, 11):
#     start = time.time()
#     loss, acc = train(epoch)
#     print(f'Epoch {epoch:02d}, Loss: {loss:.4f}, Approx. Train: {acc:.4f}')
#     train_acc, val_acc, test_acc = test()
#     print(f'Epoch: {epoch:02d}, Train: {train_acc:.4f}, Val: {val_acc:.4f}, '
#           f'Test: {test_acc:.4f}')
#     times.append(time.time() - start)
# print(f"Median time per epoch: {torch.tensor(times).median():.4f}s")