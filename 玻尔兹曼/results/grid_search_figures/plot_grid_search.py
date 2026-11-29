"""Plot all preserved validation-only search records without fitting or test scoring."""
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results'
OUT = SOURCE / 'grid_search_figures'
WINDOWS = [60, 180, 300]
BINS = [6, 8, 12]
SMOOTH = [.5, .75, 1.]
KEYS = ['window_seconds', 'bins_per_dimension', 'gaussian_sigma_bins', 'k']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return tuple(row[k] for k in KEYS)


def export_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paint(ax, matrix, fontsize=10):
    im = ax.imshow(matrix, origin='lower', cmap='Blues', vmin=0, vmax=100,
                   interpolation='nearest', aspect='auto')
    for iy in range(matrix.shape[0]):
        for ix in range(matrix.shape[1]):
            value = matrix[iy, ix]
            ax.text(ix, iy, f'{value:.2f}', ha='center', va='center', fontsize=fontsize,
                    color='white' if value >= 62 else '#18334d')
    ax.set_xticks(np.arange(-.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, matrix.shape[0], 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1)
    ax.tick_params(which='minor', left=False, bottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def star(ax, x, y, size=100):
    ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, fill=False, edgecolor='#c81d34', lw=1.6, zorder=4))
    ax.scatter(x+.30, y+.25, marker='*', s=size, color='#d51f36', edgecolors='white', linewidths=.6, zorder=5)


def legend(fig, selected, y):
    label = (f"Selected: window={selected['window_seconds']} s, B={selected['bins_per_dimension']}, "
             f"smoothing={selected['gaussian_sigma_bins']:g}, k={selected['k']:g}; "
             f"validation F1={selected['metrics']['validation']['f1']:.2%}")
    fig.legend(handles=[Line2D([0], [0], marker='*', color='none', markerfacecolor='#d51f36',
                               markeredgecolor='white', markersize=12, label=label)],
               loc='lower center', bbox_to_anchor=(.5, y), frameon=False, fontsize=10)


def main():
    sources = [SOURCE / 'all_675_combinations.json', SOURCE / 'selection.json', ROOT / 'protocol.json']
    frozen = {str(p): sha(p) for p in sources}
    rows = read(sources[0])
    selected = read(sources[1])['selected']
    ks = sorted({r['k'] for r in rows})
    assert ks == [float(x) for x in np.arange(2, 8.001, .25)]
    assert len(rows) == 675 and len({key(r) for r in rows}) == 675
    assert {key(r) for r in rows} == set(itertools.product(WINDOWS, BINS, SMOOTH, ks))
    assert all(set(r['metrics']) == {'train', 'validation'} for r in rows)
    assert all(r['metrics']['validation']['flows'] == 992 for r in rows)
    expected = max(rows, key=lambda r: (r['metrics']['validation']['f1'], r['metrics']['validation']['accuracy']))
    assert key(expected) == key(selected)
    best_f1 = selected['metrics']['validation']['f1']
    ties_f1 = sum(r['metrics']['validation']['f1'] == best_f1 for r in rows)
    ties_rule = sum((r['metrics']['validation']['f1'], r['metrics']['validation']['accuracy']) ==
                    (best_f1, selected['metrics']['validation']['accuracy']) for r in rows)
    lookup = {key(r): r for r in rows}
    OUT.mkdir(exist_ok=True)
    flat = []
    for r in rows:
        item = {k: v for k, v in r.items() if k != 'metrics'}
        item['selected'] = key(r) == key(selected)
        item['best_validation_f1_tie'] = r['metrics']['validation']['f1'] == best_f1
        for split, metrics in r['metrics'].items():
            item.update({f'{split}_{name}': value for name, value in metrics.items()})
        flat.append(item)
    slice_rows = [r for r in flat if r['k'] == selected['k']]
    assert len(slice_rows) == 27 and sum(r['selected'] for r in flat) == 1
    export_csv(OUT / 'all_675_validation_results.csv', flat)
    export_csv(OUT / 'selected_k2p5_slice_27.csv', slice_rows)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.unicode_minus': False})
    figures = []
    slice_fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.4), sharey=True)
    slice_fig.subplots_adjust(left=.065, right=.90, bottom=.28, top=.76, wspace=.13)
    audits = []
    for ax, window in zip(axes, WINDOWS):
        matrix = np.array([[lookup[(window, b, s, selected['k'])]['metrics']['validation']['f1'] * 100
                            for b in BINS] for s in SMOOTH])
        im = paint(ax, matrix, 12)
        ax.set_xticks(range(3), BINS)
        ax.set_yticks(range(3), [f'{s:g}' for s in SMOOTH])
        ax.set_xlabel('Bins per dimension, B', labelpad=8)
        ax.set_title(f'Window = {window} s', pad=12, fontsize=12)
        if window == selected['window_seconds']:
            star(ax, BINS.index(selected['bins_per_dimension']), SMOOTH.index(selected['gaussian_sigma_bins']), 115)
        audits.append({'figure': 'selected_k_slice', 'window_seconds': window, 'matrix': matrix.tolist()})
    axes[0].set_ylabel('Smoothing bandwidth (bin units)', labelpad=10)
    colorbar_ax = slice_fig.add_axes([.925, .29, .014, .46])
    slice_fig.colorbar(im, cax=colorbar_ax, label='Validation F1 (%)', ticks=[0, 20, 40, 60, 80, 100])
    slice_fig.suptitle('Boltzmann model | TQH-C2 Testbed D | selected-threshold slice', fontsize=15, y=.96)
    slice_fig.text(.5, .885, f"Fixed k = {selected['k']:g}: 27 of 675 searched combinations; each cell is validation F1 (%).", ha='center', fontsize=10)
    legend(slice_fig, selected, .105)
    slice_fig.text(.5, .075, 'Validation: 992 flows (968 normal, 24 malicious). This slice is not the entire search.', ha='center', fontsize=9.3)
    slice_fig.text(.5, .035, f'{ties_f1} combinations share the highest validation F1; the star marks the frozen choice.', ha='center', fontsize=9.3, color='#42526e')
    slice_fig.savefig(OUT / 'selected_k2p5_grid_27.png', dpi=260, facecolor='white')
    slice_fig.savefig(OUT / 'selected_k2p5_grid_27.svg', facecolor='white')
    figures.append(slice_fig)
    columns = list(itertools.product(BINS, SMOOTH))
    # Full grid: one page per window, retaining all 225 cells on each page.
    for window in WINDOWS:
        fig, ax = plt.subplots(figsize=(11.8, 11.6))
        fig.subplots_adjust(left=.09, right=.85, bottom=.16, top=.86)
        matrix = np.array([[lookup[(window, b, s, k)]['metrics']['validation']['f1'] * 100
                            for b, s in columns] for k in ks])
        im = paint(ax, matrix, 8.5)
        ax.set_xticks(range(9), [f'B={b}\ns={s:g}' for b, s in columns], fontsize=9)
        ax.set_yticks(range(25), [f'{k:g}' for k in ks], fontsize=9)
        ax.set_xlabel('Bins per dimension, B / smoothing bandwidth, s (bin units)', labelpad=10)
        ax.set_ylabel('Threshold multiplier, k', labelpad=10)
        if window == selected['window_seconds']:
            star(ax, columns.index((selected['bins_per_dimension'], selected['gaussian_sigma_bins'])), ks.index(selected['k']), 85)
        cbax = fig.add_axes([.88, .25, .018, .50])
        fig.colorbar(im, cax=cbax, label='Validation F1 (%)', ticks=[0, 20, 40, 60, 80, 100])
        fig.suptitle(f'Full validation search | window = {window} seconds', fontsize=15, y=.965)
        fig.text(.5, .915, '225 combinations on this page: 3 bin counts x 3 smoothing values x 25 threshold multipliers.', ha='center', fontsize=10)
        legend(fig, selected, .07)
        fig.text(.5, .04, 'Threshold = mu + k x sigma_residual. All scores come from saved validation records; no test metrics plotted.', ha='center', fontsize=9)
        fig.savefig(OUT / f'full_grid_window_{window}s_225.png', dpi=220, facecolor='white')
        fig.savefig(OUT / f'full_grid_window_{window}s_225.svg', facecolor='white')
        figures.append(fig)
        audits.append({'figure': 'full_grid', 'window_seconds': window, 'matrix': matrix.tolist()})
    pdf = OUT / 'Boltzmann_validation_grid_search_675.pdf'
    with PdfPages(pdf, metadata={'Title': 'Boltzmann validation hyperparameter search: 675 combinations',
                                'Subject': 'Page1 selected-k slice; pages2-4 complete saved validation grid.'}) as pages:
        for fig in figures:
            pages.savefig(fig)
    for fig in figures:
        plt.close(fig)
    # Every complete-grid number must map to the corresponding frozen record.
    for entry in audits:
        w = entry['window_seconds']
        if entry['figure'] == 'full_grid':
            for iy, k in enumerate(ks):
                for ix, (b, s) in enumerate(columns):
                    assert abs(entry['matrix'][iy][ix] / 100 - lookup[(w, b, s, k)]['metrics']['validation']['f1']) < 1e-12
        else:
            for iy, s in enumerate(SMOOTH):
                for ix, b in enumerate(BINS):
                    assert abs(entry['matrix'][iy][ix] / 100 - lookup[(w, b, s, selected['k'])]['metrics']['validation']['f1']) < 1e-12
    assert frozen == {str(p): sha(p) for p in sources}
    audit = {'passed': True, 'training_performed': False, 'test_metrics_read': False,
             'all_675_unique_candidates_preserved': True, 'all_plot_cells_match_saved_validation_records': True,
             'selected_slice_records': 27, 'pdf_pages': 4, 'selected': {k: selected[k] for k in KEYS},
             'selected_validation_f1': best_f1, 'highest_f1_ties': ties_f1, 'ties_after_accuracy_rule': ties_rule,
             'source_sha256': frozen, 'pdf_sha256': sha(pdf)}
    (OUT / 'plot_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    (OUT / 'plot_matrices.json').write_text(json.dumps(audits, indent=2) + '\n', encoding='utf-8')
    note = f'''# 玻尔兹曼模型最新验证集网格搜索

对应本轮最终配置：窗口60秒，每维12分箱，平滑带宽0.5，阈值系数k=2.5，验证F1=80.00%。这里只画验证集分数，不画测试集F1。

搜索共675组：窗口{{60,180,300}}秒 × 分箱{{6,8,12}} × 平滑带宽{{0.5,0.75,1.0}} × 阈值系数{{2,2.25,…,8}}（步长0.25，共25值）。实际拟合27个密度模型，每个模型比较25个训练正常残差阈值：τ=μ+kσ。

验证集992流（正常968，恶意24）；训练集7935流，测试集992流。选择标准为最高验证F1，并列时取较高验证Accuracy；仍并列则保留确定性遍历中较早的组合。{ties_f1}组并列达到最高验证F1，其中{ties_rule}组在上述Accuracy规则后仍并列，红星表示冻结保留的组合，不表示唯一全局最优。

`selected_k2p5_grid_27.png` / SVG：固定最终k=2.5的27组切片，与用户截图排版对应；不是完整675组搜索。横轴分箱数，纵轴平滑带宽，三个面板为不同窗口。红星是最终选择。

`all_675_validation_results.csv`：全部675组训练/验证四项指标、混淆矩阵、μ、σ、阈值及选中标记。`selected_k2p5_slice_27.csv`：主图对应27组。CSV中指标为0到1的小数，图中文字为百分数；`selected=True`标记最终选中行。

`Boltzmann_validation_grid_search_675.pdf`：共4页。第1页为27组切片，第2—4页分别展示60/180/300秒窗口下的完整225组，共覆盖全部675组。

所有图直接读取既有JSON绘制，没有重新训练、重新选参、评估测试集或改动原始实验记录。截图中的k=8、180秒窗口、验证F1=62.86%属于旧版本，不能与此处最新结果混用。当前为本轮候选范围的验证集最优，不代表全局最优；测试集此前已多次查看，本轮不是新增独立外部确认。
'''
    (OUT / '图表与数据说明.md').write_text(note, encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(OUT)


if __name__ == '__main__':
    main()
