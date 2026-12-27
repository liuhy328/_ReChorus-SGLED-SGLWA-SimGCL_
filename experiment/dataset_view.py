import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def load_corpus(dataset_dir):
    pkl_path = os.path.join(dataset_dir, "BaseReader.pkl")
    with open(pkl_path, "rb") as f:
        corpus = pickle.load(f)
    return corpus

def get_interactions(corpus, phase="train"):
    """返回 (user_ids, item_ids) 的 numpy 数组。"""
    if hasattr(corpus, "train_clicked_set") and phase == "train":
        users, items = [], []
        for u, its in corpus.train_clicked_set.items():
            users.extend([u] * len(its))
            items.extend(its)
        return np.array(users, dtype=np.int64), np.array(items, dtype=np.int64)
    # 退回到 data_df
    df = corpus.data_df[phase]
    return df["user_id"].values.astype(np.int64), df["item_id"].values.astype(np.int64)

def subsample_matrix(u_ids, i_ids, n_users, n_items, K=200, seed=0):
    """
    随机采 K 个用户和 K 个物品，返回二值子矩阵 (K x K) 及对应的全局 id。
    期望密度 = 原数据集密度。
    """
    rng = np.random.default_rng(seed)
    users_sel = rng.choice(np.arange(n_users), size=min(K, n_users), replace=False)
    items_sel = rng.choice(np.arange(n_items), size=min(K, n_items), replace=False)

    u_map = -np.ones(n_users, dtype=np.int64)
    i_map = -np.ones(n_items, dtype=np.int64)
    u_map[users_sel] = np.arange(len(users_sel))
    i_map[items_sel] = np.arange(len(items_sel))

    su = u_map[u_ids]; si = i_map[i_ids]
    mask = (su >= 0) & (si >= 0)
    sub = np.zeros((len(users_sel), len(items_sel)), dtype=np.float32)
    sub[su[mask], si[mask]] = 1.0
    return sub, users_sel, items_sel

def plot_binary(sub_mat, ax, title):
    ax.imshow(sub_mat, cmap="Greys", vmin=0, vmax=1,
              interpolation="none", aspect="auto")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("sampled items")
    ax.set_ylabel("sampled users")
    ax.set_xticks([]); ax.set_yticks([])

def plot_binned_density(sub_mat, ax, title, block=4):
    """
    把 KxK 子矩阵按 block x block 聚合，得到每个块的交互占比。
    比二值点阵更适合稀疏图，因为点太少时肉眼难辨。
    """
    K = sub_mat.shape[0]
    n_blk = K // block
    density = sub_mat[:n_blk * block, :n_blk * block].reshape(
        n_blk, block, n_blk, block).mean(axis=(1, 3))
    im = ax.imshow(density, cmap="YlOrRd", vmin=0, vmax=1,
                   interpolation="nearest", aspect="auto")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("items (4x4 binned)")
    ax.set_ylabel("users (4x4 binned)")
    ax.set_xticks([]); ax.set_yticks([])
    return im

if __name__ == "__main__":
    datasets = [
        ("Grocery_and_Gourmet_Food", r"../data/Grocery_and_Gourmet_Food"),
        ("MovieLens_1M",             r"../data/MovieLens_1M"),
    ]
    K = 200
    SEED = 0

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    for row, (name, ddir) in enumerate(datasets):
        corpus = load_corpus(ddir)
        u_ids, i_ids = get_interactions(corpus, "train")
        n_users = corpus.n_users
        n_items = corpus.n_items

        sub, _, _ = subsample_matrix(u_ids, i_ids, n_users, n_items, K=K, seed=SEED)

        # 报告子矩阵的实际密度，作为图注
        density = sub.mean()
        print(f"{name}: n_users={n_users}, n_items={n_items}, "
              f"interactions={len(u_ids)}, density={density:.4f}")

        # 左列：二值点阵
        plot_binary(sub, axes[row, 0],
                    f"{name}\nbinary ({K}x{K}, density={density:.4f})")
        # 右列：4x4 分箱密度
        im = plot_binned_density(sub, axes[row, 1],
                                 f"{name}\nbinned density (4x4 blocks)")
        plt.colorbar(im, ax=axes[row, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("fig_dataset_subsample.png", dpi=300, bbox_inches="tight")
    plt.show()