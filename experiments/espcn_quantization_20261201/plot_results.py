"""Render the independent BSDS500 comparison from its paired bootstrap summary."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


METHODS = (('band', '仅量化区间', '#7c8795'), ('plain_band', '直接压低接缝跳变＋区间', '#79a5b8'),
           ('prefilter', '斜率校正 → ESPCN', '#ca6e2d'), ('seam_band', 'ESPCN → 斜率校正＋区间', '#13675e'))
GROUPS = ('jpeg', 'mixed', 'jpeg_q25', 'mixed_q25')
LABELS = ('仅 JPEG · Q45–85', '模糊＋JPEG · Q45–85', '仅 JPEG · Q25', '模糊＋JPEG · Q25')


def plot(path, output):
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    results = json.loads(path.read_text(encoding='utf-8'))['test']
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True, gridspec_kw={'wspace': .20})
    fig.patch.set_facecolor('#faf9f6')
    for panel, metric, axis_title in zip(axes, ('psnr_y', 'edge_on'), ('PSNR-Y 增量（dB）', '接缝梯度误差下降（8 位亮度）'), strict=True):
        panel.set_facecolor('#faf9f6')
        for index, (arm, name, color) in enumerate(METHODS):
            samples = [results[g][arm + '_vs_base'][metric] for g in GROUPS]
            center = np.array([entry['delta'] for entry in samples])
            bounds = np.array([entry['ci95'] for entry in samples]).T
            if metric == 'edge_on':
                center, bounds = -255 * center, -255 * bounds[::-1]
            panel.errorbar(center, np.arange(len(GROUPS)) + (index - 1.5) * .15,
                           xerr=np.vstack((center - bounds[0], bounds[1] - center)),
                           linestyle='none', marker='o', markersize=6, capsize=3, elinewidth=1.5, color=color, label=name)
        panel.set_title(axis_title, loc='left', fontsize=12, color='#193033', pad=11)
        panel.axvline(0, color='#74807d', linewidth=.9)
        panel.grid(axis='x', color='#dce0db', alpha=.75, linestyle=':')
        for y in (0.5, 1.5, 2.5):
            panel.axhline(y, color='#eaece6', lw=.8)
        panel.tick_params(axis='both', length=0, pad=8, labelcolor='#294046')
        for spine in panel.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(4), LABELS)
    axes[0].set_ylim(3.5, -.5)
    fig.subplots_adjust(left=.19, right=.965, top=.79, bottom=.21)
    fig.text(.19, .94, '沿 JPEG 块网格校正接缝', fontsize=21, weight='bold', color='#173233', va='top')
    fig.text(.19, .865, 'BSDS500 独立图像集 · 200 张图 · 3 个冻结 ESPCN×2 权重', fontsize=10, color='#4b5e61')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc='lower left', bbox_to_anchor=(.179, .025), fontsize=10)
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('figure', type=Path)
    args = parser.parse_args()
    plot(args.summary, args.figure)


if __name__ == '__main__':
    main()
