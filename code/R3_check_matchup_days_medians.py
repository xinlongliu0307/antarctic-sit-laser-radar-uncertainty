#!/usr/bin/env python3
"""
Two checks of the published matchup file behind statements in the manuscript.

Check 1: on how many days were the matchups acquired (352 in the manuscript)?
Check 2: are the ESS Table 1 medians (Weddell 0.188 m, Ross 0.156 m) computed
         over all matchups or over positive retrievals only?

Run on Gadi (read-only; nothing is written):
    module load python3/3.9.2
    source ~/cryo2ice_env/bin/activate
    python R3_check_matchup_days_medians.py

An optional argument gives another path to the matchup CSV.
"""
import sys

import numpy as np
import pandas as pd

CSV = ('/g/data/gv90/xl1657/phd/M2_workspace/output/snow_thickness/'
       'snow_thickness_with_amsr2_all.csv')
DELTA, ETA_S = 0.70, 1.2628          # published constants
R_EARTH_KM = 6371.0
GAP_KM = 200.0                       # a new track starts after a gap this long


def n_tracks_by_gap(g, gap_km=GAP_KM):
    """Count tracks in one day's matchups, taken in file order."""
    la, lo = np.radians(g['lat'].values), np.radians(g['lon'].values)
    a = (np.sin(np.diff(la) / 2) ** 2
         + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(np.diff(lo) / 2) ** 2)
    step_km = 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))
    return 1 + int((step_km > gap_km).sum())


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else CSV
    d = pd.read_csv(path)
    print('file   :', path)
    print('columns:', list(d.columns))

    # same winter Weddell/Ross selection as the published analysis
    d['date8'] = d['date'].astype(str).str.replace('-', '').str[:8]
    month = d['date8'].str[4:6].astype(int)
    if 'sector' not in d.columns:
        d['sector'] = np.where((d['lon'] >= -62) & (d['lon'] <= 15), 'Weddell',
                               np.where((d['lon'] >= 160) | (d['lon'] <= -140), 'Ross', 'Other'))
    keep = month.between(5, 10) & d['sector'].isin(['Weddell', 'Ross']) & (d['lat'] <= -50)
    d = d[keep].copy()
    print('matchups:', d['sector'].value_counts().to_dict(),
          '(published: Weddell 47735, Ross 34606)')

    # ---------------------------------------------------------------- Check 2
    print('\nCHECK 2  snow-depth medians (m)')
    d['hs'] = (d['is2_fb_wm'] - d['cs2_rfb']) / (DELTA * ETA_S)
    groups = [(name, g) for name, g in d.groupby('sector')] + [('Pooled', d)]
    for name, g in groups:
        neg = 100.0 * (g['hs'] <= 0).mean()
        med_all = g['hs'].median()
        med_pos = g.loc[g['hs'] > 0, 'hs'].median()
        print('  %-8s n=%6d  negative=%5.1f%%  median all=%.3f  median positive only=%.3f'
              % (name, len(g), neg, med_all, med_pos))
    print('  ESS Table 1 medians: Weddell 0.188, Ross 0.156')

    # ---------------------------------------------------------------- Check 1
    print('\nCHECK 1  days and tracks (manuscript: 352 days)')
    print('  days with matchups:', d['date8'].nunique())
    keys = ('track', 'orbit', 'file', 'granule', 'rgt', 'cycle', 'pass')
    cols = [c for c in d.columns if any(k in c.lower() for k in keys)]
    if not cols:
        print('  no track, orbit or file column in the CSV')
    for c in cols:
        print('  unique values of %s: %d' % (c, d[c].nunique()))
    n_gap = sum(n_tracks_by_gap(g) for _, g in d.groupby('date8', sort=False))
    print('  tracks by %.0f km gaps, in file order: %d' % (GAP_KM, n_gap))
    by_sector = {s: sum(n_tracks_by_gap(g) for _, g in ds.groupby('date8', sort=False))
                 for s, ds in d.groupby('sector')}
    print('  the same, counted within each sector:', by_sector)


if __name__ == '__main__':
    main()
