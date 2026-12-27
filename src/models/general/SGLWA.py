# -*- coding: UTF-8 -*-
"""SGL-WA: SGL without augmentation.
Reference: "SGL: Self-supervised Graph Learning for Recommendation" Wu et al., SIGIR'2021.
Paper ablation: SGL-WA removes graph augmentation and applies contrastive learning to the unaugmented representations.
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp

from models.BaseModel import GeneralModel
from models.general.SGLED import LGCNEncoderSGL


class SGLWA(GeneralModel):
    reader = 'BaseReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'n_layers', 'batch_size', 'ssl_weight', 'ssl_tau']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--n_layers', type=int, default=3)
        parser.add_argument('--ssl_weight', type=float, default=0.1,
                            help='Contrastive loss weight lambda.')
        parser.add_argument('--ssl_tau', type=float, default=0.2,
                            help='InfoNCE temperature tau.')
        return GeneralModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.n_layers = args.n_layers
        self.ssl_weight = args.ssl_weight
        self.ssl_tau = args.ssl_tau

        # 只构建原图；SGL-WA 不做任何图增强
        self.norm_adj = self._build_adjmat(corpus.train_clicked_set)
        self.sparse_adj = self._to_sparse_tensor(self.norm_adj)

        self._define_params()
        self.apply(self.init_weights)

    # ---------------- 图构建 ----------------

    def _build_adjmat(self, clicked_set):
        """构建归一化邻接矩阵 D^{-1/2} A D^{-1/2}。无 edge dropout。"""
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
        self.encoder = LGCNEncoderSGL(self.user_num, self.item_num, self.emb_size)

    def forward(self, feed_dict):
        user, items = feed_dict['user_id'], feed_dict['item_id']

        # 只编码一次
        u_emb, i_emb = self.encoder(user, items, self.sparse_adj, self.n_layers)
        prediction = (u_emb[:, None, :] * i_emb).sum(dim=-1)
        out = {'prediction': prediction.view(feed_dict['batch_size'], -1)}

        if not self.training or self.ssl_weight <= 0:
            return out

        # SGL-WA：两个视图 = 同一表示（正样本 z_i^T z_i = 1）
        out.update({
            'u_emb': u_emb,
            'i_emb': i_emb,
            'user_id': user,
            'item_id': items,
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
        """z1, z2 已 L2 归一化，对角线为正样本。"""
        logits = torch.matmul(z1, z2.T) / self.ssl_tau
        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(logits, labels)

    def loss(self, out_dict):
        rec_loss = super().loss(out_dict)
        if self.ssl_weight <= 0:
            return rec_loss

        # 用户侧：同一表示自身对比
        u = F.normalize(out_dict['u_emb'], dim=1)
        u = self._dedup_emb(u, out_dict['user_id'])
        cl_user = self._info_nce(u, u)

        # 物品侧：同一表示自身对比
        i_ids = out_dict['item_id'].reshape(-1)
        i = F.normalize(out_dict['i_emb'].reshape(-1, self.emb_size), dim=1)
        i = self._dedup_emb(i, i_ids)
        cl_item = self._info_nce(i, i)

        return rec_loss + self.ssl_weight * (cl_user + cl_item)

    # ---------------- Dataset ----------------

    class Dataset(GeneralModel.Dataset):
        """默认负采样逻辑；SGL-WA 无需重采样图，因此不重写 actions_before_epoch。"""
        pass