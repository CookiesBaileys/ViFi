#encoding=utf-8
#author: liang xinyan
#email: liangxinyan48@163.com

import time
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.metrics.cluster import normalized_mutual_info_score as NMI
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler
# from util.MNC import MNC
from joblib import Parallel, delayed
from minepy import MINE, cstats
import dcor._fast_dcov_avl
from scipy.stats import pearsonr, spearmanr, kendalltau
from util import config
import copy
from tqdm import tqdm

asso_measure = config.get_config()['asso_measure']
n_jobs = config.get_config()['n_jobs']

from sklearn.metrics import normalized_mutual_info_score


# metric_type='DC'
# data_fns = ['wiki', 'tvgraz', 'wikiv2']
# data_name = data_fns[1]
# AF_save_fn = os.path.join('feats')
# if not os.path.exists(AF_save_fn):
#     os.makedirs(AF_save_fn, exist_ok=True)

def data_expand(X):
    '''
    数据增强：将X扩展为X、X²、X³，
    然后两两组合求和（X+X², X+X³, X²+X³），
    最后将三组新特征矩阵按元素求和融合为一个特征矩阵X_expand。
    输入：X shape=[n_samples, n_features]
    输出：X_expand shape=[n_samples, n_features]
    '''
    X1 = X
    X2 = X ** 2
    X3 = X ** 3
    sum1 = X1 + X2
    sum2 = X1 + X3
    sum3 = X2 + X3
    X_expand = sum1 + sum2 + sum3  # 按元素求和
    return X_expand


def get_couped_cor_mat(X, X_expand=None, n_expands=2, is_p_test=True, fast=False, is_constaint=False, exponent=1, batch_size=10000):
    '''
    计算coupled 系数矩阵
    Input:
        X: 原始的数据表示，shape =[n_samples,n_features]
        X_expand: X的扩展矩阵,默认为None,shape=[n_samples,n_features*n_expands],
                  通过data_expand(X,n_expands=2)方法得到.
        n_expands: X的扩展阶数，默认2
        is_p_test: 两个变量计算person相关系数时，是否p检验，默认Ture，进行p检验
    Output:
        coupled_cor: X的coupled 系数矩阵，shape = [n_features*n_expands,n_features*n_expands]
    '''
    # coupled 系数矩阵 [n_features*n_expands,n_features*n_expands]
    if X_expand is None:
        X_expand = data_expand(X)

    n_samples, n_features = X.shape
    len_coupled_cor = n_features * n_expands
    # coupled_cor = np.zeros((len_coupled_cor, len_coupled_cor))
    coupled_cor = np.ones((len_coupled_cor, len_coupled_cor))  #2023/9/2 by lxy
    coupled_p = np.zeros((len_coupled_cor, len_coupled_cor))

    def get_DC_X(XX):
        X1, X2 = [], []
        for i in range(len_coupled_cor):
            for j in range(i+1, len_coupled_cor):
                X1.append(i)
                X2.append(j)
        return np.array(X1), np.array(X2)

    def get_NMI_X(XX):
        # discretizer = KBinsDiscretizer(n_bins=20, encode='ordinal', strategy='uniform')
        # 使用KBinsDiscretizer将数据离散化，n_bins参数表示将数据分为20个区间，encode参数表示将离散化后的数据编码为序数，strategy参数表示将数据均匀地分配到各个区间
        discretizer = KBinsDiscretizer(encode='ordinal', strategy='uniform')
        # 使用fit_transform方法将数据离散化
        XX1 = discretizer.fit_transform(XX)
        # XX1=XX
        # 将离散化后的数据赋值给XX1
        X1, X2 = [], []
        # 初始化两个空列表X1和X2
        for i in range(len_coupled_cor):
            # 遍历len_coupled_cor范围内的所有元素
            for j in range(i+1, len_coupled_cor):
                # 遍历i+1到len_coupled_cor范围内的所有元素
                X1.append(XX1[:, i])
                # 将XX1的第i列数据添加到X1列表中
                X2.append(XX1[:, j])
                # 将XX1的第j列数据添加到X2列表中
        return np.array(X1), np.array(X2)
        # 将X1和X2转换为numpy数组并返回


    s = time.time()
    print('=====================', asso_measure)
    if asso_measure == 'PC':  # 表示选择皮尔逊相关系数（Pearson Correlation Coefficient）作为关联度量
        # 计算成对相关性，评估计算这些相关性所需的时间。
        coupled_cor = 1 - pairwise_distances(np.transpose(X_expand), metric='correlation', n_jobs=-1)
        run_time = time.time() - s
        print('************** Times', n_samples, len_coupled_cor, time.time() - s, run_time / 3600.0)
    elif asso_measure == 'SC':
        # coupled_cor, _ = spearmanr(X_expand, X_expand)
        a = X_expand.shape[1]
        coupled_cor = np.zeros((a, a))
        for i in range(a):
            for j in range(a):  # 计算第i列和第j列之间的Spearman相关系数
                coupled_cor[i, j], _ = spearmanr(X_expand[i], X_expand[j])
    elif asso_measure == 'kendalltau':
        a = X_expand.shape[1]
        coupled_cor = np.zeros((a, a))
        for i in range(a):  # 循环遍历所有特征对，并将结果存储在coupled_cor[i, j]中
            for j in range(a):
                coupled_cor[i, j], _ = kendalltau(X_expand[i], X_expand[j])
        # x, y = get_DC_X(X_expand)
        # corr_feat_pool = Parallel(n_jobs=n_jobs)(delayed(kendalltau)(i, j) for i, j in zip(x, y))
        #
        # 计算两两之间的互信息,评估它们之间的依赖关系
    elif asso_measure == 'MIC':
        coupled_cor, _ = cstats(np.transpose(X_expand), np.transpose(X_expand), alpha=9, c=5, est="mic_approx")
    elif asso_measure == 'MICe':
        coupled_cor, _ = cstats(np.transpose(X_expand), np.transpose(X_expand), alpha=9, c=5, est="mic_e")
        # coupled_cor, _ = cstats(np.transpose(X_expand), np.transpose(X_expand), alpha=15, c=7, est="mic_e")
    elif asso_measure == 'DC':
        # cat /proc/cpuinfo| grep "processor"| wc -l
        # https://github.com/vnmabus/dcor   https://github.com/hoihui/distcorr
        X1, X2 = get_DC_X(X_expand)
        print('1 data size', X1.shape)
        if batch_size is None:
            print('It is Me')
            # 计算距离相关系数
            corr_feat_pool = dcor.rowwise(dcor.distance_correlation, X_expand[:, X1], X_expand[:, X2],
                                exponent=exponent, compile_mode=dcor.CompileMode.COMPILE_PARALLEL)
        else:
            corr_feat_pool1 = []
            X1_len = X1.shape[0]
            epoch = int(np.ceil(X1_len/batch_size))
            for i in tqdm(range(epoch)):
                if i == (epoch-1) and epoch*batch_size > X1_len:
                    temp = dcor.rowwise(dcor.distance_correlation, X_expand[:, X1[i * batch_size: X1_len]].T,
                                        X_expand[:, X2[i * batch_size: X1_len]].T,
                                        exponent=exponent, compile_mode=dcor.CompileMode.COMPILE_PARALLEL)
                else:
                    temp = dcor.rowwise(dcor.distance_correlation, X_expand[:, X1[i*batch_size: (i+1)*batch_size]].T,
                                              X_expand[:, X2[i*batch_size: (i+1)*batch_size]].T,
                                              exponent=exponent, compile_mode=dcor.CompileMode.COMPILE_PARALLEL)
                print(i, epoch, batch_size, temp.shape)
                corr_feat_pool1.append(temp)
            corr_feat_pool = np.concatenate(corr_feat_pool1)
            print('2 data size', corr_feat_pool.shape)
    
    # 计算两个数据集之间的归一化互信息（NMI）
    elif asso_measure == 'NMI':
        x, y = get_NMI_X(X_expand)
        corr_feat_pool = Parallel(n_jobs=n_jobs)(delayed(NMI)(i, j, average_method='min') for i, j in zip(x, y))
    elif asso_measure == 'MNC':  # 最大归一化互信息
        x, y = get_DC_X(X_expand)
        # print(x.shape, y.shape)
        corr_feat_pool = Parallel(n_jobs=n_jobs)(delayed(MNC)(
            np.expand_dims(i, -1), np.expand_dims(j, -1)) for i, j in zip(x, y))
    run_time = time.time() - s
    # print('************** Times  ', n_samples, len_coupled_cor, time.time() - s, run_time / 3600.0)
    if asso_measure in ['NMI', 'DC', 'MNC']:  # 获得关联矩阵
        k = 0
        for i in range(len_coupled_cor):
            for j in range(i+1, len_coupled_cor):
                coupled_cor[i, j], coupled_cor[j, i] = corr_feat_pool[k], corr_feat_pool[k]
                k += 1
        print("The association matrix has been obtained!")
    # 进行P检验
    if is_p_test:  # 矩阵中值大于或等于0.05的对应位置的coupled_cor矩阵元素设置为0
        coupled_cor[coupled_p >= 0.05] = 0
    # coupled_cor = np.linalg.inv(coupled_cor)
    if is_constaint:  # 对coupled_cor矩阵进行归一化处理
        coupled_cor_01 = (coupled_cor+1)*0.5
        coupled_cor = coupled_cor_01/np.sum(coupled_cor_01, axis=0)
    return coupled_cor


def getX_coupled_feas(X, coupled_cor_mat, is_norm=False):
    '''
    计算X的coupled特征
    Input：
        X: 要计算coupled特征矩阵的原始数据表示，shape=[n_samples,n_features]
        coupled_cor_mat: coupled 系数矩阵，shape = [n_features*n_expands,n_features*n_expands],
                            通过get_couped_cor_mat(X,X_expand=None,n_expands=2,is_p_test = True)方法获得.
        is_norm: when True, similar_X = (similar_X-mean)/std
    Output:
        X_coupled_feas:coupled features表示矩阵，shape=[n_samples,n_features*n_expands]
    '''
    n_samples, n_features = X.shape
    n_coupled_feats = coupled_cor_mat.shape[1]
    n_expands = (int)(n_coupled_feats / n_features)
    # 对应论文中的W：阶乘分之一
    W = np.array([1 / np.math.factorial(x + 1) for x in range(n_expands)] * n_features)  # 阶乘系数
    X_expand = data_expand(X)
    X_expand = X_expand * W
    X_coupled_feas = np.matmul(X_expand, coupled_cor_mat.T)  # 得到论文里最后的数据表示
    # X_coupled_feas = X_expand

    from sklearn.preprocessing import StandardScaler
    if is_norm:
        X_coupled_feas = StandardScaler().fit_transform(X_coupled_feas)
        # X_coupled_feas = MinMaxScaler().fit_transform(X_coupled_feas)
    # np.save(os.path.join(AF_save_fn, data_name+'-'+metric_type+'-'+str(n_expands)), X_coupled_feas)
    return X_coupled_feas



# if __name__ == '__main__':
#     X = np.array([[1,2,3],
#                   [5,2,4],
#                   [2,8,3],
#                   [1,2,2]])
#     mine = MINE(alpha=0.6, c=15, est="mic_e")
#     mine.compute_score(X)
#     # mine.compute_score(np.transpose(X), np.transpose(X))
#     coupled_cor = mine.mic()
#     print('======', coupled_cor.shape)
