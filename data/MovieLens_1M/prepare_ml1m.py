# -*- coding: UTF-8 -*-
"""
Prepare MovieLens-1M in ReChorus standard Leave-One-Out sequential format (5-core),
matching both ReChorus's Grocery_and_Gourmet_Food and SAFA (IEEE TKDE 2026) Table II.
"""

import os
import ssl
import zipfile
import urllib.request
import numpy as np
import pandas as pd


def prepare_ml1m(data_root: str):
    raw_dir = os.path.join(data_root, 'MovieLens_1M', 'ml-1m')
    os.makedirs(raw_dir, exist_ok=True)
    ratings_path = os.path.join(raw_dir, 'ml-1m', 'ratings.dat')
    if not os.path.exists(ratings_path):
        zip_path = os.path.join(raw_dir, 'ml-1m.zip')
        if not os.path.exists(zip_path):
            url = 'https://files.grouplens.org/datasets/movielens/ml-1m.zip'
            try:
                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ctx = ssl.create_default_context()
            print(f'Downloading {url} -> {zip_path} ...')
            with urllib.request.urlopen(url, context=ctx, timeout=60) as r, open(zip_path, 'wb') as f:
                f.write(r.read())
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(raw_dir)

    out_dir = os.path.join(data_root, 'ML_1M_Seq')
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(ratings_path, sep='::', engine='python',
                     names=['user_id', 'item_id', 'rating', 'time'])
    while True:
        u_cnt = df['user_id'].value_counts()
        i_cnt = df['item_id'].value_counts()
        valid_u = u_cnt[u_cnt >= 5].index
        valid_i = i_cnt[i_cnt >= 5].index
        new_df = df[df['user_id'].isin(valid_u) & df['item_id'].isin(valid_i)]
        if len(new_df) == len(df):
            break
        df = new_df

    u_map = {u: idx + 1 for idx, u in enumerate(sorted(df['user_id'].unique()))}
    i_map = {i: idx + 1 for idx, i in enumerate(sorted(df['item_id'].unique()))}
    df = df.copy()
    df['user_id'] = df['user_id'].map(u_map)
    df['item_id'] = df['item_id'].map(i_map)
    df = df[['user_id', 'item_id', 'time']].sort_values(
        ['user_id', 'time'], kind='mergesort'
    ).reset_index(drop=True)

    n_u = df['user_id'].nunique()
    n_i = df['item_id'].nunique()
    df['rank_from_end'] = df.groupby('user_id').cumcount(ascending=False)
    test_df = df[df['rank_from_end'] == 0].drop(columns=['rank_from_end']).reset_index(drop=True)
    dev_df = df[df['rank_from_end'] == 1].drop(columns=['rank_from_end']).reset_index(drop=True)
    train_df = df[df['rank_from_end'] >= 2].drop(columns=['rank_from_end']).reset_index(drop=True)

    clicked = df.groupby('user_id')['item_id'].apply(set).to_dict()

    def add_negs(split_df, seed_offset):
        rng = np.random.default_rng(2024 + seed_offset)
        negs_list = []
        for uid in split_df['user_id'].values:
            cset = clicked[uid]
            chosen = []
            while len(chosen) < 99:
                cand = rng.integers(1, n_i + 1, size=150)
                for c in cand:
                    c = int(c)
                    if c not in cset and c not in chosen:
                        chosen.append(c)
                        if len(chosen) == 99:
                            break
            negs_list.append(chosen)
        split_df = split_df.copy()
        split_df['neg_items'] = negs_list
        return split_df

    dev_df = add_negs(dev_df, 1)
    test_df = add_negs(test_df, 2)

    train_df.sort_values(['time', 'user_id'], kind='mergesort').to_csv(
        os.path.join(out_dir, 'train.csv'), sep='\t', index=False
    )
    dev_df.sort_values(['time', 'user_id'], kind='mergesort').to_csv(
        os.path.join(out_dir, 'dev.csv'), sep='\t', index=False
    )
    test_df.sort_values(['time', 'user_id'], kind='mergesort').to_csv(
        os.path.join(out_dir, 'test.csv'), sep='\t', index=False
    )
    print(f'Prepared ML_1M_Seq: users={n_u}, items={n_i}, '
          f'train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}')


if __name__ == '__main__':
    data_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    prepare_ml1m(data_root)
