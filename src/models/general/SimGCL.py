# -*- coding: UTF-8 -*-
"""SimGCL: Simple Graph Contrastive Learning
Reference: "Are Graph Augmentations Necessary? Simple Graph Contrastive Learning for
Recommendation" Yu et al., SIGIR'2022.
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp

from models.BaseModel import GeneralModel


class LGCNEncoderSimGCL(nn.Module):
    """LightGCN encoder that optionally adds per-layer uniform noise."""

    def __init__(self, user_count, item_count, emb_size):
        super().__init__()
        self.user_count = user_count
        self.item_count = item_count
        self.emb_size = emb_size
        initializer = nn.init.xavier_uniform_
        self.embedding_dict = nn.ParameterDict({
            'user_emb': nn.Parameter(initializer(torch.empty(user_count, emb_size))),
            'item_emb': nn.Parameter(initializer(torch.empty(item_count, emb_size))),
        })

    def forward(self, users, items, sparse_norm_adj, n_layers,
                perturbed=False, eps=0.1):
        ego = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], dim=0)
        all_emb = []
        for _ in range(n_layers):
            ego = torch.sparse.mm(sparse_norm_adj, ego)
            if perturbed:
                # SimGCL noise: sign(x) * L2_normalize(U(0,1)) * eps
                random_noise = torch.rand_like(ego)
                ego = ego + torch.sign(ego) * F.normalize(random_noise, dim=-1) * eps
            all_emb.append(ego)
        if not all_emb:
            raise ValueError('n_layers must be at least 1 for SimGCL.')
        all_emb = torch.stack(all_emb, dim=1).mean(dim=1)
        user_all = all_emb[:self.user_count]
        item_all = all_emb[self.user_count:]
        return user_all[users], item_all[items]


class SimGCL(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'batch_size',
                      'ssl_weight', 'ssl_tau', 'eps']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=3)
        parser.add_argument('--ssl_weight', type=float, default=0.1,
                            help='Contrastive loss weight lambda.')
        parser.add_argument('--ssl_tau', type=float, default=0.2,
                            help='InfoNCE temperature tau.')
        parser.add_argument('--eps', type=float, default=0.1,
                            help='Magnitude of uniform noise added after each layer.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.ssl_weight = args.ssl_weight
        self.ssl_tau = args.ssl_tau
        self.eps = args.eps

        # SimGCL 只使用原图，无任何图增强
        self.norm_adj = self._build_adjmat(corpus.train_clicked_set)
        self.sparse_adj = self._to_sparse_tensor(self.norm_adj)

        self._define_params()
        self.apply(self.init_weights)

    # ---------------- 图构建 ----------------

    def _build_adjmat(self, clicked_set):
        """D^{-1/2} A D^{-1/2}，无 edge dropout。"""
        users, items = [], []
        for u, its in clicked_set.items():
            n = len(its)
            if n == 0:
                continue
            users.extend([u] * n)
            items.extend(its)
        users = np.asarray(users, dtype=np.int64)
        items = np.asarray(items, dtype=np.int64)

        R = sp.coo_matrix(
            (np.ones(len(users), dtype=np.float32), (users, items)),
            shape=(self.user_num, self.item_num)
        ).tocsr()
        # Ensure the interaction graph is binary (one edge per user-item pair).
        R.data[:] = 1.0

        adj = sp.bmat([[None, R], [R.T, None]], format='coo', dtype=np.float32)
        rowsum = np.asarray(adj.sum(1)).flatten() + 1e-10
        d_inv = np.power(rowsum, -0.5)
        d_inv[np.isinf(d_inv)] = 0.0
        d_mat = sp.diags(d_inv)
        return d_mat.dot(adj).dot(d_mat).tocsr()

    def _to_sparse_tensor(self, sp_mat):
        coo = sp_mat.tocoo()
        indices = torch.LongTensor(np.vstack([coo.row, coo.col]))
        values = torch.from_numpy(coo.data).float()
        shape = torch.Size(coo.shape)
        return torch.sparse_coo_tensor(
            indices, values, shape, dtype=torch.float32
        ).coalesce().to(self.device)

    # ---------------- 参数与 forward ----------------

    def _define_params(self):
        self.encoder = LGCNEncoderSimGCL(self.user_num, self.item_num, self.emb_size)

    def forward(self, feed_dict):
        user, items = feed_dict['user_id'], feed_dict['item_id']

        # 主视图：不加噪，用于 BPR 与评估
        u_emb, i_emb = self.encoder(user, items, self.sparse_adj, self.n_layers,
                                     perturbed=False)
        prediction = (u_emb[:, None, :] * i_emb).sum(dim=-1)
        out = {'prediction': prediction.view(feed_dict['batch_size'], -1)}

        # 评估或关闭 CL 时只返回主视图
        if not self.training or self.ssl_weight <= 0:
            return out

        # 两个对比视图：各自独立采样每层噪声
        u_emb_1, i_emb_1 = self.encoder(user, items, self.sparse_adj, self.n_layers,
                                         perturbed=True, eps=self.eps)
        u_emb_2, i_emb_2 = self.encoder(user, items, self.sparse_adj, self.n_layers,
                                         perturbed=True, eps=self.eps)

        out.update({
            'u_emb_1': u_emb_1, 'u_emb_2': u_emb_2,
            'i_emb_1': i_emb_1, 'i_emb_2': i_emb_2,
            'user_id': user, 'item_id': items,
        })
        return out

    # ---------------- 对比损失 ----------------

    @staticmethod
    def _dedup_emb(emb, ids):
        """按 ids 去重并取平均；scatter 实现，无 Python 循环。"""
        uniq, inverse = torch.unique(ids, return_inverse=True)
        num_u = uniq.size(0)
        unique_emb = torch.zeros(num_u, emb.size(1), device=emb.device, dtype=emb.dtype)
        count = torch.zeros(num_u, 1, device=emb.device, dtype=emb.dtype)
        inv = inverse.unsqueeze(1).expand_as(emb)
        unique_emb.scatter_add_(0, inv, emb)
        count.scatter_add_(0, inverse.unsqueeze(1), torch.ones_like(emb[:, :1]))
        return unique_emb / count.clamp(min=1)

    def _info_nce(self, z1, z2):
        """z1, z2 已 L2 归一化；对角线为正样本对。"""
        logits = torch.matmul(z1, z2.T) / self.ssl_tau
        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(logits, labels)

    def loss(self, out_dict):
        rec_loss = super().loss(out_dict)
        if self.ssl_weight <= 0:
            return rec_loss

        # 用户侧 InfoNCE：两个噪声视图
        u1 = F.normalize(out_dict['u_emb_1'], dim=1)
        u2 = F.normalize(out_dict['u_emb_2'], dim=1)
        u1 = self._dedup_emb(u1, out_dict['user_id'])
        u2 = self._dedup_emb(u2, out_dict['user_id'])
        cl_user = self._info_nce(u1, u2)

        # 物品侧 InfoNCE：候选展平后去重
        i_ids = out_dict['item_id'].reshape(-1)
        i1 = F.normalize(out_dict['i_emb_1'].reshape(-1, self.emb_size), dim=1)
        i2 = F.normalize(out_dict['i_emb_2'].reshape(-1, self.emb_size), dim=1)
        i1 = self._dedup_emb(i1, i_ids)
        i2 = self._dedup_emb(i2, i_ids)
        cl_item = self._info_nce(i1, i2)

        return rec_loss + self.ssl_weight * (cl_user + cl_item)

    # ---------------- Dataset ----------------

    class Dataset(GeneralModel.Dataset):
        """默认负采样逻辑；SimGCL 不需要动态图重建。"""
        pass