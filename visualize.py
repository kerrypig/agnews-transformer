import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

results = Path('results')
figures = results / 'figures'
classes = ['World', 'Sports', 'Business', 'Sci/Tech']
runs = ['20261203_014253', '20261203_015213', '20261203_020103']


# 获取并计算的训练曲线
def plot_training():
    with (results / f'metrics_{runs[0]}.csv').open() as f:
        rows = list(csv.DictReader(f))

    epoch = [int(r['epoch']) for r in rows]
    best = epoch[np.argmax([float(r['val_acc']) for r in rows])]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ['loss', 'acc'], ['Loss', 'Accuracy']):
        ax.plot(epoch, [float(r['train_' + key]) for r in rows], label='Train')
        ax.plot(epoch, [float(r['val_' + key]) for r in rows], label='Validation')
        ax.axvline(best, color='gray', linestyle='--', label=f'Best: {best}')
        ax.axvline(epoch[-1], color='black', linestyle=':', label=f'Stop: {epoch[-1]}')
        ax.set(xlabel='Epoch (zero-based)', ylabel=title, title=title)
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(figures / 'training_curves.png', dpi=300)
    plt.close(fig)


# 从计算指标和confusion matrix
def plot_confusion():
    matrices, scores = [], []
    print('Model / Seed / Test Accuracy / Macro-F1')
    for seed, run in enumerate(runs):
        with (results / f'test_predictions_transformer_{run}.csv').open() as f:
            rows = list(csv.DictReader(f))
        y = [int(r['true_label']) for r in rows]
        pred = [int(r['pred_label']) for r in rows]
        matrices.append(confusion_matrix(y, pred, labels=range(4)))
        acc = accuracy_score(y, pred)
        f1 = f1_score(y, pred, labels=range(4), average='macro')
        scores.append([acc, f1])
        print(f'Transformer / {seed} / {acc:.4%} / {f1:.4%}')

    acc, f1 = np.mean(scores, axis=0)
    print(f'Transformer / Mean / {acc:.4%} / {f1:.4%}')

    # 优先用baseline的预测文件，否则使用 baseline.py 中的实验记录
    baseline_files = sorted(results.glob('test_predictions_baseline_*.csv'))
    if baseline_files:
        with baseline_files[-1].open() as f:
            rows = list(csv.DictReader(f))
        y = [int(r['true_label']) for r in rows]
        pred = [int(r['pred_label']) for r in rows]
        baseline = confusion_matrix(y, pred, labels=range(4))
        source = baseline_files[-1].name
    else:
        baseline = np.array([[1750, 40, 65, 45], [18, 1860, 10, 12],
                             [54, 15, 1693, 138], [48, 20, 117, 1715]])
        source = 'Recorded matrix in models/baseline.py'
    acc = np.trace(baseline) / baseline.sum()
    f1 = np.mean(2 * np.diag(baseline) / (baseline.sum(0) + baseline.sum(1)))
    print(f'Baseline / 42 / {acc:.4%} / {f1:.4%}')
    print('Baseline source:', source)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout='constrained')
    for ax, cm, title in zip(axes, [baseline, np.mean(matrices, axis=0)],
                             ['TF-IDF + Logistic Regression', 'Transformer (3-seed mean)']):
        im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1900)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f'{cm[i, j]:.1f}' if title.startswith('Transformer') else f'{cm[i, j]:d}',
                        ha='center', va='center', color='white' if cm[i, j] > 950 else 'black')
        ax.set(xticks=range(4), yticks=range(4), xticklabels=classes, yticklabels=classes,
               xlabel='Predicted label', ylabel='True label', title=title)
        ax.tick_params(axis='x', labelrotation=20)
    fig.colorbar(im, ax=axes, shrink=0.75, label='Number of examples')
    fig.savefig(figures / 'confusion_matrices.png', dpi=300)
    plt.close(fig)


# 根据 transformer.py 的结构画图
def plot_model():
    layers = ['Input token IDs (B, T)', 'Embedding: 20,000 x 128',
              'Sinusoidal PE + Dropout (0.1)',
              'Encoder block x 2\n4-head self-attention + Add & Norm\nFFN (128 -> 512 -> 128) + Add & Norm',
              'Masked Mean Pooling (B, 128)', 'Linear (128 -> 4)', 'Output logits (B, 4)']

    fig, ax = plt.subplots(figsize=(5.5, 7))
    ax.set(xlim=(0, 1), ylim=(-0.6, 6.6))
    ax.axis('off')
    for i, layer in enumerate(layers):
        y = 6 - i
        ax.text(0.5, y, layer, ha='center', va='center', fontsize=11,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray'))
        if i < len(layers) - 1:
            ax.annotate('', xy=(0.5, y - 0.72), xytext=(0.5, y - 0.28),
                        arrowprops=dict(arrowstyle='->', color='gray'))
    ax.set_title('Small Transformer Encoder')
    fig.savefig(figures / 'transformer_architecture.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    figures.mkdir(parents=True, exist_ok=True)
    plot_training()
    plot_confusion()
    plot_model()
    print('Figures saved to', figures)
