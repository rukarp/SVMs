
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# エージェントごとの設定
# (クラス-1の個数, クラス+1の個数,
#  Beta分布のパラメータa, b, マージン付近の割合)
settings = [
    (40, 20, 1.5, 4.0, 0.2),
    (20, 40, 2.0, 2.0, 0.5),
    (32, 28, 4.0, 1.5, 0.4),
    (24, 36, 0.8, 0.8, 0.6),
    (36, 24, 2.0, 5.0, 0.3),
    (28, 32, 5.0, 2.0, 0.5),
]


def generate_class(n, label, a, b, near_ratio):

    # x1方向の分布
    x1 = rng.beta(a, b, n)

    # 分離面 x2 = -0.5*x1 + 0.8
    boundary = -0.5 * x1 + 0.8

    # x2方向の移動可能な最大距離
    if label == 1:
        max_d = 1.0 - boundary
    else:
        max_d = boundary

    # マージン付近のデータ
    near = rng.random(n) < near_ratio

    d = np.empty(n)

    d[near] = (
        rng.uniform(0.01, 0.10, near.sum())
        * max_d[near]
    )

    # 分離面から離れたデータ
    d[~near] = (
        rng.uniform(0.15, 0.95, (~near).sum())
        * max_d[~near]
    )

    # 分離面の上下に配置
    x2 = boundary + label * d

    X = np.column_stack([x1, x2])
    Y = np.full(n, label)

    return X, Y


# =====================================
# 訓練データ生成
# =====================================

X_train = []
Y_train = []

for n_neg, n_pos, a, b, near_ratio in settings:

    X_neg, Y_neg = generate_class(
        n_neg, -1, a, b, near_ratio
    )

    X_pos, Y_pos = generate_class(
        n_pos, +1, a, b, near_ratio
    )

    X = np.vstack([X_neg, X_pos])
    Y = np.concatenate([Y_neg, Y_pos])

    # シャッフル
    idx = rng.permutation(60)

    X_train.append(X[idx])
    Y_train.append(Y[idx])

X_train = np.array(X_train)
Y_train = np.array(Y_train)

# 集約データ
X_train_all = X_train.reshape(360, 2)
Y_train_all = Y_train.reshape(360)


# =====================================
# テストデータ生成
# =====================================

X_test_neg, Y_test_neg = generate_class(
    44, -1, 2.0, 2.0, 0.4
)

X_test_pos, Y_test_pos = generate_class(
    46, +1, 2.0, 2.0, 0.4
)

X_test = np.vstack([X_test_neg, X_test_pos])
Y_test = np.concatenate([Y_test_neg, Y_test_pos])

# シャッフル
idx = rng.permutation(90)

X_test = X_test[idx]
Y_test = Y_test[idx]


# =====================================
# エージェントごとの可視化
# =====================================

"""fig, axes = plt.subplots(2, 3, figsize=(13, 8))

for i, ax in enumerate(axes.flat):

    ax.scatter(
        X_train[i, :, 0],
        X_train[i, :, 1],
        c=Y_train[i],
        cmap='bwr',
        vmin=-1,
        vmax=1,
        edgecolors='black',
        alpha=0.8
    )

    x = np.linspace(0, 1, 100)

    ax.plot(
        x,
        -0.5 * x + 0.8,
        'k--',
        label='True boundary'
    )

    ax.set_title(f'Agent {i+1}')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('$x_1$')
    ax.set_ylabel('$x_2$')
    ax.grid()

plt.tight_layout()
plt.show()


# =====================================
# 集約データとテストデータの可視化
# =====================================

plt.figure(figsize=(8, 6))

plt.scatter(
    X_train_all[:, 0],
    X_train_all[:, 1],
    c=Y_train_all,
    cmap='bwr',
    vmin=-1,
    vmax=1,
    edgecolors='black',
    label='Train'
)

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=Y_test,
    cmap='bwr',
    vmin=-1,
    vmax=1,
    marker='x',
    s=60,
    label='Test'
)

x = np.linspace(0, 1, 100)

plt.plot(
    x,
    -0.5 * x + 0.8,
    'k--',
    label='True boundary'
)

plt.xlim(0, 1)
plt.ylim(0, 1)
plt.xlabel('$x_1$')
plt.ylabel('$x_2$')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()"""


# =====================================
# 配列サイズ・データ範囲の確認
# =====================================

print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)
print("X_train_all:", X_train_all.shape)
print("Y_train_all:", Y_train_all.shape)
print("X_test:", X_test.shape)
print("Y_test:", Y_test.shape)

print("\nData range:")
print("X_train min:", X_train.min(axis=(0, 1)))
print("X_train max:", X_train.max(axis=(0, 1)))

print("\nClass distribution:")
for i in range(6):
    print(
        f"Agent {i+1}: "
        f"-1 = {np.sum(Y_train[i] == -1)}, "
        f"+1 = {np.sum(Y_train[i] == 1)}"
    )


# =====================================
# MPIでの使用例
# =====================================

# from mpi4py import MPI
#
# comm = MPI.COMM_WORLD
# rank = comm.Get_rank()
# size = comm.Get_size()
#
# assert size == 6
#
# X_local = X_train[rank]
# Y_local = Y_train[rank]
