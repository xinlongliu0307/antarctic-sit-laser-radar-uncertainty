#!/usr/bin/env python
"""
R3_Step11_v9_segment_correlation.py

Segment-scale uncertainty against the CRISTAL requirements when penetration
fraction and bulk sea-ice density are allowed to vary within a segment.

Reuses R3_Step11_v7_segment_uncertainty.py unchanged (imported, not edited):
segment construction, MRD filters, the v7 Monte Carlo, and all constants.

Cases (snow density is drawn once per segment in every case; freeboards are
drawn per matchup in every case, as in v7):
  shared     v7 segment_mc, unchanged: delta and rho_i drawn once per segment.
             Reproduces the manuscript (25 km, F2: 3,443 segments).
  shared_r1  new routine with r = 1; same model as 'shared', different random
             stream. Checks that the new routine agrees with v7.
  half       r = 0.5: z_i = sqrt(r) z_seg + sqrt(1-r) e_i for delta and for the
             Gaussian part of rho_i; ice-type component once per segment.
  indep      r = 0: delta and rho_i independent per matchup; ice-type component
             drawn per matchup from that matchup's own MYI weight.
  freeboard-only (parameters fixed) is run once, with the v7 routine.

Outputs go to /g/data/gv90/xl1657/phd/MS3_JSTARS_R2/out (nothing in
M3_workspace is written).

Run (compute node or PBS):
  python R3_Step11_v9_segment_correlation.py                 # 25 km, F2, all cases
  python R3_Step11_v9_segment_correlation.py --all-lengths   # 5-100 km
"""
import os
import sys
import time
import json
import argparse

import numpy as np
import pandas as pd

WS_CODE = os.environ.get('M3_CODE', '/g/data/gv90/xl1657/phd/M3_workspace/code')
sys.path.insert(0, WS_CODE)
import R3_Step11_v7_segment_uncertainty as v7          # noqa: E402

OUT_DIR = os.environ.get('MS3_R2_OUT', '/g/data/gv90/xl1657/phd/MS3_JSTARS_R2/out')
CASES = {'shared': None, 'shared_r1': 1.0, 'half': 0.5, 'indep': 0.0}
SEED_OFFSET = {'shared': 0, 'shared_r1': 300, 'half': 100, 'indep': 200}


def segment_mc_corr(is2, cs2, seg_idx, seg_n, f_seg, f_m, r, n_mc, seed):
    """Like v7.segment_mc, but delta and rho_i vary within segments.

    r is the fraction of the delta and rho_i variance shared by all matchups
    of a segment. Snow density stays shared per segment. For r = 0 the
    ice-type component is drawn per matchup from f_m, otherwise once per
    segment from f_seg (as in v7).
    """
    rng = np.random.default_rng(seed)
    n_seg, n_match = len(seg_n), len(is2)
    inv_n = 1.0 / seg_n
    a, b = np.sqrt(r), np.sqrt(1.0 - r)
    hs_seg = np.empty((n_mc, n_seg))
    hi_seg = np.empty((n_mc, n_seg))

    for k in range(n_mc):
        # penetration fraction
        zd = a * rng.standard_normal(n_seg)[seg_idx] + b * rng.standard_normal(n_match)
        d_m = np.clip(v7.DELTA_BASELINE + v7.DELTA_SIGMA * zd, *v7.DELTA_CLIP)

        # snow density: shared per segment, as in v7 (unbounded)
        rs_m = rng.normal(v7.RHO_S_CENTRAL, v7.RHO_S_SIGMA, n_seg)[seg_idx]

        # bulk sea-ice density: component, then partly shared Gaussian draw
        if r > 0.0:
            is_myi = (rng.random(n_seg) < f_seg)[seg_idx]
        else:
            is_myi = rng.random(n_match) < f_m
        mu_c = np.where(is_myi, v7.RHO_I_MYI_MU, v7.RHO_I_FYI_MU)
        sg_c = np.where(is_myi, v7.RHO_I_MYI_SIGMA, v7.RHO_I_FYI_SIGMA)
        zr = a * rng.standard_normal(n_seg)[seg_idx] + b * rng.standard_normal(n_match)
        ri_m = np.minimum(mu_c + sg_c * zr, v7.RHO_I_UPPER_CAP)

        # independent per-matchup freeboard noise, as in v7
        is2_k = is2 + rng.normal(0.0, v7.FB_SIGMA_RAW, n_match)
        cs2_k = cs2 + rng.normal(0.0, v7.FB_SIGMA_RAW, n_match)

        eta_m = (1 + 0.51 * rs_m / 1000.0) ** 1.5
        hs_m = (is2_k - cs2_k) / (d_m * eta_m)
        hi_m = v7.compute_ice_thickness(is2_k, hs_m, rs_m, ri_m, v7.RHO_W_CENTRAL)

        hs_seg[k] = np.bincount(seg_idx, weights=hs_m, minlength=n_seg) * inv_n
        hi_seg[k] = np.bincount(seg_idx, weights=hi_m, minlength=n_seg) * inv_n
    return hs_seg, hi_seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all-lengths', action='store_true',
                    help='Run 5, 10, 25, 50 and 100 km (default: 25 km only).')
    ap.add_argument('--filter', type=str, default='F2_mrd280_330')
    ap.add_argument('--cases', type=str, default='shared,shared_r1,half,indep')
    ap.add_argument('--n-mc', type=int, default=v7.N_MC)
    ap.add_argument('--tag', type=str, default='v9')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    cases = args.cases.split(',')

    t_start = time.time()
    print('=' * 74)
    print('R3 Step 11 v9: within-segment correlation of delta and rho_i')
    print(f'  cases: {cases}   filter: {args.filter}   N_MC = {args.n_mc:,}')
    print('=' * 74)

    # ── identical to v7 main: load, order, central values, filters ──────
    df = pd.read_pickle(f'{v7.M3_OUTPUT}/R3_input_d070_icetype.pkl')
    if 'subsector' not in df.columns:
        df['subsector'] = v7.assign_subsector_vec(df['lon'].values)
    df = df.sort_values(['date', 'lat', 'lon']).reset_index(drop=True)
    lat = df['lat'].values.astype(np.float64)
    lon = df['lon'].values.astype(np.float64)
    day = df['date'].values.astype(str)
    is2 = df['is2_fb_wm'].values.astype(np.float64)
    cs2 = df['cs2_rfb'].values.astype(np.float64)
    sectors = df['sector'].values
    subsectors = df['subsector'].values
    f_all = np.clip(df['myi_frac'].values.astype(np.float64) / 100.0, 0.0, 1.0)

    hs_c = (is2 - cs2) / (v7.DELTA_BASELINE * v7.ETA_S)
    hfi_c = is2 - hs_c
    mu_all = v7.mixture_rho_i_central(df['myi_frac'].values)
    hi_c = v7.compute_ice_thickness(is2, hs_c, v7.RHO_S_CENTRAL, mu_all, v7.RHO_W_CENTRAL)
    FILTERS = {
        'F0_none':       np.ones(len(df), dtype=bool),
        'F1_mrd280':     hfi_c >= v7.MRD_FB_MIN_M,
        'F2_mrd280_330': (hfi_c >= v7.MRD_FB_MIN_M) & (hi_c >= v7.MRD_THICK_MIN_M),
    }
    fmask = FILTERS[args.filter]

    seg_lens = v7.SEG_LENS_KM if args.all_lengths else [25.0]
    rows, summary = [], {}

    for L in seg_lens:
        seg_idx_all, _ = v7.build_segments(lat, lon, day, L)
        seg_idx_f, _ = v7.compact_segments(seg_idx_all, fmask)
        seg_n = np.bincount(seg_idx_f)
        big = np.isin(seg_idx_f, np.flatnonzero(seg_n >= v7.MIN_PER_SEG))
        idx_f = np.flatnonzero(fmask)[big]
        seg_idx, _ = v7.compact_segments(seg_idx_f, big)
        seg_n = np.bincount(seg_idx).astype(np.float64)
        n_seg = len(seg_n)
        f_m = f_all[idx_f]
        f_seg = np.bincount(seg_idx, weights=f_m) / seg_n
        icetype_seg = np.where(f_seg >= v7.MYI_THRESHOLD_PCT / 100.0, 'MYI', 'FYI')
        first = np.zeros(n_seg, dtype=np.int64)
        np.maximum.at(first, seg_idx, np.arange(len(seg_idx)))
        sec_seg = sectors[idx_f][first]
        sub_seg = subsectors[idx_f][first]

        runs = [(c, False) for c in cases] + [('freeboard-only', True)]
        for case, fixed in runs:
            t0 = time.time()
            seed = 1101 + int(L) + SEED_OFFSET.get(case, 0)
            if fixed or case == 'shared':
                hs_seg, hi_seg = v7.segment_mc(is2[idx_f], cs2[idx_f], seg_idx, seg_n,
                                               f_seg, n_mc=args.n_mc, seed=1101 + int(L),
                                               params_fixed=fixed)
            else:
                hs_seg, hi_seg = segment_mc_corr(is2[idx_f], cs2[idx_f], seg_idx, seg_n,
                                                 f_seg, f_m, CASES[case], args.n_mc, seed)
            hs_sig, hi_sig = hs_seg.std(axis=0), hi_seg.std(axis=0)
            dt = time.time() - t0

            for i in range(n_seg):
                rows.append({
                    'seg_len_km': L, 'filter': args.filter, 'case': case,
                    'sector': sec_seg[i], 'subsector': sub_seg[i],
                    'icetype': icetype_seg[i], 'myi_weight': float(f_seg[i]),
                    'n_matchups': int(seg_n[i]),
                    'hs_sigma': float(hs_sig[i]), 'hi_sigma': float(hi_sig[i]),
                    'meets_mrd380': bool(hs_sig[i] <= v7.MRD_SNOW_M),
                    'meets_mrd330': bool(hi_sig[i] <= v7.MRD_THICK_M),
                })
            key = f'{L:g}km_{args.filter}_{case}'
            summary[key] = {
                'n_segments': int(n_seg),
                'median_hs_sigma_m': float(np.median(hs_sig)),
                'median_hi_sigma_m': float(np.median(hi_sig)),
                'frac_meeting_mrd380': float((hs_sig <= v7.MRD_SNOW_M).mean()),
                'frac_meeting_mrd330': float((hi_sig <= v7.MRD_THICK_M).mean()),
                'runtime_s': round(dt, 1), 'by_region': {},
            }
            for reg in v7.REGIONS_V6:
                m = v7.get_region_mask_v6(sec_seg, sub_seg, icetype_seg, reg)
                if m.sum():
                    summary[key]['by_region'][reg] = {
                        'n_segments': int(m.sum()),
                        'median_hs_sigma_m': float(np.median(hs_sig[m])),
                        'median_hi_sigma_m': float(np.median(hi_sig[m])),
                        'frac_meeting_mrd380': float((hs_sig[m] <= v7.MRD_SNOW_M).mean()),
                        'frac_meeting_mrd330': float((hi_sig[m] <= v7.MRD_THICK_M).mean()),
                    }
            print(f'  {L:>5.0f} km  {case:<15s} n_seg={n_seg:>6,}  '
                  f'hs_sig={np.median(hs_sig):.4f} m ({100*(hs_sig <= v7.MRD_SNOW_M).mean():5.1f}% <= 0.05)  '
                  f'hi_sig={np.median(hi_sig):.4f} m ({100*(hi_sig <= v7.MRD_THICK_M).mean():5.1f}% <= 0.15)  '
                  f'({dt:.0f}s)', flush=True)
            del hs_seg, hi_seg

    csv_path = f'{OUT_DIR}/R3_segment_correlation_{args.tag}.csv'
    json_path = f'{OUT_DIR}/R3_segment_correlation_summary_{args.tag}.json'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    with open(json_path, 'w') as fh:
        json.dump({'n_mc': args.n_mc, 'filter': args.filter,
                   'cases': {c: CASES.get(c) for c in cases},
                   'method': ('Snow density shared per segment; freeboards per matchup; '
                              'delta and rho_i with shared fraction r (shared: v7 routine).'),
                   'configurations': summary}, fh, indent=2)
    print(f'\n  Saved: {csv_path}\n  Saved: {json_path}')
    print(f'Step 11 v9 complete in {time.time() - t_start:.1f} s')


if __name__ == '__main__':
    main()
