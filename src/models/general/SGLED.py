# -*- coding: UTF-8 -*-
"""SGL-ED: Edge Dropout based Graph Contrastive Learning
Reference: "SGL: Self-supervised Graph Learning for Recommendation" Wu et al., SIGIR'2021.
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp

from models.BaseModel import GeneralModel


class LGCNEncoderSGL(nn.Module):
    """LightGCN encoder that accepts an external sparse adjacency at forward time."""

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

    def forward(self, users, items, sparse_norm_adj, n_layers):
        ego = torch.cat([self.embedding_dict['user_emb'], self.embedding_dict['item_emb']], dim=0)
        all_emb = [ego]
        for _ in range(n_layers):
            ego = torch.sparse.mm(sparse_norm_adj, ego)
            all_emb.append(ego)
        all_emb = torch.stack(all_emb, dim=1).mean(dim=1)
        user_all = all_emb[:self.user_count]
        item_all = all_emb[self.user_count:]
        return user_all[users], item_all[items]


class SGLED(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'batch_size',
                      'drop_ratio', 'ssl_weight', 'ssl_tau', 'adj_update_freq']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=3)
        parser.add_argument('--drop_ratio', type=float, default=0.1,
                            help='Edge dropout ratio for graph augmentation.')
        parser.add_argument('--ssl_weight', type=float, default=0.1,
                            help='Contrastive loss weight lambda.')
        parser.add_argument('--ssl_tau', type=float, default=0.2,
                            help='InfoNCE temperature tau.')
        parser.add_argument('--adj_update_freq', type=int, default=0,
                            help='Resample edge-dropout graphs every N training batches. '
                                 '0 = once per epoch; '
                                 '1 = every batch; '
                                 'N = every N batches.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.drop_ratio = args.drop_ratio
        self.ssl_weight = args.ssl_weight
        self.ssl_tau = args.ssl_tau
        self.adj_update_freq = args.adj_update_freq

        # 预存边列表（向量化采样用）
        self._edge_users, self._edge_items = self._extract_edges(corpus.train_clicked_set)

        # 主视图：原图（无 dropout），用于 BPR 与评估
        self.norm_adj = self._sample_adjmat(drop_ratio=0.0)
        self.sparse_adj = self._to_sparse_tensor(self.norm_adj)

        # dropout 视图占位；若启用 CL 则在初始化后立即采样一次
        self.sparse_adj_1 = self.sparse_adj
        self.sparse_adj_2 = self.sparse_adj
        self._batch_counter = 0

        self._define_params()
        self.apply(self.init_weights)

        if self.ssl_weight > 0:
            self._resample_adj()

    # ---------------- 边列表与图构建 ----------------

    @staticmethod
    def _extract_edges(clicked_set):
        users, items = [], []
        for u, its in clicked_set.items():
            n = len(its)
            if n == 0:
                continue
            users.extend([u] * n)
            items.extend(its)
        return (np.asarray(users, dtype=np.int64),
                np.asarray(items, dtype=np.int64))

    def _sample_adjmat(self, drop_ratio):
        """向量化构建 D^{-1/2} A D^{-1/2}。drop_ratio>0 时对每条边独立丢弃。"""
        if drop_ratio > 0:
            keep = np.random.rand(len(self._edge_users)) > drop_ratio
            users = self._edge_users[keep]
            items = self._edge_items[keep]
        else:
            users = self._edge_users
            items = self._edge_items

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

    def _resample_adj(self):
        self.sparse_adj_1 = self._to_sparse_tensor(self._sample_adjmat(self.drop_ratio))
        self.sparse_adj_2 = self._to_sparse_tensor(self._sample_adjmat(self.drop_ratio))

    # ---------------- 参数与前向 ----------------

    def _define_params(self):
        self.encoder = LGCNEncoderSGL(self.user_num, self.item_num, self.emb_size)

    def forward(self, feed_dict):
        user, items = feed_dict['user_id'], feed_dict['item_id']

        u_emb, i_emb = self.encoder(user, items, self.sparse_adj, self.n_layers)
        prediction = (u_emb[:, None, :] * i_emb).sum(dim=-1)
        out = {'prediction': prediction.view(feed_dict['batch_size'], -1)}

        # 评估阶段或 CL 关闭时，直接返回（避免多余计算）
        if not self.training or self.ssl_weight <= 0:
            return out

        # per-N-batch 采样：adj_update_freq=1 即论文严格每 batch 采样
        if self.adj_update_freq > 0:
            self._batch_counter += 1
            if self._batch_counter % self.adj_update_freq == 0:
                self._resample_adj()

        u_emb_1, i_emb_1 = self.encoder(user, items, self.sparse_adj_1, self.n_layers)
        u_emb_2, i_emb_2 = self.encoder(user, items, self.sparse_adj_2, self.n_layers)

        out.update({
            'u_emb_1': u_emb_1, 'u_emb_2': u_emb_2,
            'i_emb_1': i_emb_1, 'i_emb_2': i_emb_2,
            'user_id': user, 'item_id': items,
        })
        return out

    # ---------------- 对比损失 ----------------

    @staticmethod
    def _dedup_emb(emb, ids):
        """按 ids 去重并取平均。scatter 实现，无 Python 循环。"""
        uniq, inverse = torch.unique(ids, return_inverse=True)
        num_u = uniq.size(0)
        unique_emb = torch.zeros(num_u, emb.size(1), device=emb.device, dtype=emb.dtype)
        count = torch.zeros(num_u, 1, device=emb.device, dtype=emb.dtype)
        inv = inverse.unsqueeze(1).expand_as(emb)
        unique_emb.scatter_add_(0, inv, emb)
        count.scatter_add_(0, inverse.unsqueeze(1), torch.ones_like(emb[:, :1]))
        return unique_emb / count.clamp(min=1)

    def _info_nce(self, z1, z2):
        """z1, z2 已 L2 归一化，对角线为正样本。"""
        logits = torch.matmul(z1, z2.T) / self.ssl_tau
        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(logits, labels)

    def loss(self, out_dict):
        rec_loss = super().loss(out_dict)
        if self.ssl_weight <= 0:
            return rec_loss

        # 用户侧 InfoNCE
        u1 = F.normalize(out_dict['u_emb_1'], dim=1)
        u2 = F.normalize(out_dict['u_emb_2'], dim=1)
        u1 = self._dedup_emb(u1, out_dict['user_id'])
        u2 = self._dedup_emb(u2, out_dict['user_id'])
        cl_user = self._info_nce(u1, u2)

        # 物品侧 InfoNCE（候选展平后去重）
        i_ids = out_dict['item_id'].reshape(-1)
        i1 = F.normalize(out_dict['i_emb_1'].reshape(-1, self.emb_size), dim=1)
        i2 = F.normalize(out_dict['i_emb_2'].reshape(-1, self.emb_size), dim=1)
        i1 = self._dedup_emb(i1, i_ids)
        i2 = self._dedup_emb(i2, i_ids)
        cl_item = self._info_nce(i1, i2)

        return rec_loss + self.ssl_weight * (cl_user + cl_item)

    # ---------------- Dataset ----------------

    class Dataset(GeneralModel.Dataset):
        def actions_before_epoch(self):
            super().actions_before_epoch()
            # 每 epoch 开始至少采样一次；per-batch 模式由 forward 内计数触发
            if self.phase == 'train' and self.model.ssl_weight > 0 \
                    and self.model.adj_update_freq == 0:
                self.model._resample_adj()
                self.model._batch_counter = 0