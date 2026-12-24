"""Print a sorted Markdown comparison table from results/experiments.csv.

Usage:
    python tools/compare_results.py
    python tools/compare_results.py --csv ./results/experiments.csv --data ETTh1 --pred_len 96
"""

import argparse
import csv
import os
import sys


DISPLAY_COLS = [
    'branch', 'model', 'data', 'pred_len', 'mse', 'mae', 'params_m', 'train_time_sec', 'commit'
]


def main():
    parser = argparse.ArgumentParser(description='Compare Long-Term Forecasting experiment results')
    parser.add_argument('--csv', type=str, default='./results/experiments.csv', help='Path to experiments.csv')
    parser.add_argument('--data', type=str, default=None, help='Filter by dataset key (e.g. ETTh1)')
    parser.add_argument('--pred_len', type=int, default=None, help='Filter by pred_len (e.g. 96)')
    parser.add_argument('--branch', type=str, default=None, help='Filter by git branch substring')
    parser.add_argument('--model', type=str, default=None, help='Filter by model name substring')
    parser.add_argument('--sort_by', type=str, default='mse', choices=['mse', 'mae', 'rmse', 'train_time_sec'])
    parser.add_argument('--top', type=int, default=50, help='Maximum rows to display')
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f'No results file found at: {args.csv}')
        print('Run at least one experiment first to generate experiments.csv.')
        sys.exit(0)

    with open(args.csv, 'r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))

    filtered = []
    for r in rows:
        if args.data and r.get('data') != args.data:
            continue
        if args.pred_len is not None and str(r.get('pred_len')) != str(args.pred_len):
            continue
        if args.branch and args.branch.lower() not in r.get('branch', '').lower():
            continue
        if args.model and args.model.lower() not in r.get('model', '').lower():
            continue
        filtered.append(r)

    if not filtered:
        print('No matching experiments found for the given filters.')
        sys.exit(0)

    def _sort_key(row):
        try:
            return float(row.get(args.sort_by, 'inf'))
        except ValueError:
            return float('inf')

    filtered.sort(key=_sort_key)
    filtered = filtered[:args.top]

    header = '| ' + ' | '.join(DISPLAY_COLS) + ' |'
    sep = '| ' + ' | '.join('---' for _ in DISPLAY_COLS) + ' |'
    print(header)
    print(sep)
    for r in filtered:
        vals = [str(r.get(c, '')) for c in DISPLAY_COLS]
        print('| ' + ' | '.join(vals) + ' |')


if __name__ == '__main__':
    main()
