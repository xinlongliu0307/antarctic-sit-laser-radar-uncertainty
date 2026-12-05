"""E2-12, v2: build the delta sweep from the Figure 4.5 routine itself.

Run on a Gadi login node, from the thesis worktree:
    cd /g/data/gv90/xl1657/phd/thesis_E2-12/code_thesis
    python /g/data/gv90/xl1657/phd/thesis_E2-12/E212_make_sweep_v2.py

Reads  R3_Step02_v4_coupled.py and R3_Step05_v6_figures.py (both unchanged)
Writes R3_Step03b_delta_sweep_E212b.py  and  R3_Step05_E212_fig47.py

The sweep script is R3_Step02_v4_coupled.py with three changes:
  1. Experiment A runs unchanged (so rng(42) reaches the same state and
     draws the same 5,000-matchup subsample), but its .npz goes to
     thesis_E2-12/out, not to the workspace;
  2. Experiment B is replaced by a loop over sigma_delta that uses the
     identical per-parameter routine and seeds (300 + ip); only the
     penetration draw takes sigma_delta from the loop;
  3. the result is written to thesis_E2-12/out, and the point
     sigma_delta = 0.20 is compared with R3_ExpB_d070_v4.json.
The figure script is R3_Step05_v6_figures.py with its figure folder and
delta-sweep input redirected to thesis_E2-12.
"""
import re, sys

E12 = '/g/data/gv90/xl1657/phd/thesis_E2-12'

# ---------------------------------------------------------------- sweep
src = open('R3_Step02_v4_coupled.py').read()

cut = "var_contributions = {p: np.zeros(n_sub) for p in params}"
if src.count(cut) != 1:
    sys.exit(f'STOP: Experiment B marker found {src.count(cut)} times (expected 1).')
head = src.split(cut)[0]

npz_old = "np.savez_compressed(f'{M3_OUTPUT}/R3_ExpA_d070_v4.npz', **save_dict)"
if head.count(npz_old) != 1:
    sys.exit('STOP: Experiment A save line not found exactly once.')
head = head.replace(npz_old,
    f"np.savez_compressed('{E12}/out/R3_ExpA_d070_v4_replay.npz', **save_dict)  # E2-12")

for w in ['to_csv', 'json.dump', 'savefig']:
    if w in head:
        sys.exit(f'STOP: Experiment A part also contains "{w}"; check before running.')

tail = f'''
# =====================================================================
# E2-12: penetration-uncertainty sweep with the Figure 4.5 routine
# =====================================================================
E12_OUT = '{E12}/out'
np.save(f'{{E12_OUT}}/E212_idx_sub.npy', idx_sub)
SIGMAS = [float(s) for s in os.environ.get(
    'E212_SIGMAS', '0.02,0.05,0.10,0.15,0.20,0.25,0.30,0.40').split(',')]


def decompose(ip, param, delta_sigma=DELTA_SIGMA):
    """Experiment B routine of R3_Step02_v4_coupled.py, unchanged except that
    the penetration draw takes delta_sigma as an argument."""
    rng_p = np.random.default_rng(300 + ip)
    hi_samples = np.zeros((N_MC, n_sub))
    for trial in range(N_MC):
        is2_t = is2_c.copy()
        cs2_t = cs2_c.copy()
        rho_s_t = RHO_S_CENTRAL
        rho_i_t = mu_sub.copy()
        delta_t = DELTA_BASELINE
        if param == 'fb_is2':
            is2_t += rng_p.normal(0, FB_SIGMA_RAW, n_sub)
        elif param == 'fb_cs2':
            cs2_t += rng_p.normal(0, FB_SIGMA_RAW, n_sub)
        elif param == 'rho_s':
            rho_s_t = rng_p.normal(RHO_S_CENTRAL, RHO_S_SIGMA)
        elif param == 'rho_i':
            rho_i_draws = rng_p.normal(loc=mu_sub, scale=sigma_sub)
            rho_i_t = np.minimum(rho_i_draws, RHO_I_UPPER_CAP)
        elif param == 'delta':
            # same draw as sample_delta(1, rng_p)[0], with sigma from the sweep
            d = rng_p.normal(DELTA_BASELINE, delta_sigma, size=1)
            delta_t = np.clip(d, DELTA_CLIP[0], DELTA_CLIP[1])[0]
        eta_t = (1 + 0.51 * (rho_s_t if isinstance(rho_s_t, (int, float))
                 else rho_s_t) / 1000.0)**1.5
        hs_t = (is2_t - cs2_t) / (delta_t * eta_t)
        hi_samples[trial] = compute_ice_thickness(is2_t, hs_t, rho_s_t,
                                                   rho_i_t, RHO_W_CENTRAL)
    return np.var(hi_samples, axis=0)


print("\\nE2-12 sweep: the four other parameters do not depend on sigma_delta")
fixed = {{}}
for ip, param in enumerate(params):
    if param != 'delta':
        fixed[param] = decompose(ip, param)
        print(f"  {{param:8s}} done")
ip_delta = params.index('delta')

masks = {{r: get_region_mask(sectors_sub, subsectors_sub, r) for r in REGIONS}}
masks['all'] = np.ones(n_sub, dtype=bool)

rows = []
for s in SIGMAS:
    var = dict(fixed)
    var['delta'] = decompose(ip_delta, 'delta', s)
    tot = sum(var.values())
    for r, m in masks.items():
        row = {{'delta_sigma': s, 'region': r, 'n': int(m.sum())}}
        for p in params:
            row[f'frac_{{p}}'] = float(np.mean(var[p][m]) / np.mean(tot[m]) * 100)
        row['frac_fb_combined'] = row['frac_fb_is2'] + row['frac_fb_cs2']
        rows.append(row)
    print("  sigma_delta = %.2f: " % s + "  ".join(
        "%s d=%.1f r=%.1f" % (rw['region'], rw['frac_delta'], rw['frac_rho_i'])
        for rw in rows if rw['delta_sigma'] == s))

out_csv = os.environ.get('E212_OUT', f'{{E12_OUT}}/R3_delta_sweep_E212.csv')
pd.DataFrame(rows).to_csv(out_csv, index=False)
print(f"\\nSaved: {{out_csv}}")

# ---- check: the point 0.20 against Figure 4.5 (renormalised json) ----
ref = json.load(open(f'{{M3_OUTPUT}}/R3_ExpB_d070_v4.json'))
print("\\nCheck at sigma_delta = 0.20 (Figure 4.5 vs sweep), rho_i / delta, %:")
worst = 0.0
for r in list(REGIONS) + ['all']:
    tot_ref = sum(ref[p][r] for p in params)
    f45 = [100 * ref[p][r] / tot_ref for p in ('rho_i', 'delta')]
    sw = [rw for rw in rows if rw['region'] == r and abs(rw['delta_sigma'] - 0.20) < 1e-9]
    if not sw:
        print("  0.20 not in SIGMAS; no check"); break
    sw = [sw[0]['frac_rho_i'], sw[0]['frac_delta']]
    worst = max(worst, abs(f45[0] - sw[0]), abs(f45[1] - sw[1]))
    print(f"  {{r:10s}} Fig4.5 {{f45[0]:5.1f}} / {{f45[1]:5.1f}}   sweep {{sw[0]:5.1f}} / {{sw[1]:5.1f}}")
print(f"  largest difference: {{worst:.3f}} percentage points")
'''

open('R3_Step03b_delta_sweep_E212b.py', 'w').write(head + tail)
print('ok  written R3_Step03b_delta_sweep_E212b.py')

# --------------------------------------------------------------- figure
f = open('R3_Step05_v6_figures.py').read()
imp = "from R3_config_v4 import *"
if f.count(imp) != 1:
    sys.exit('STOP: config import not found exactly once in the figure script.')
f = f.replace(imp, imp + f"\nM3_FIGURES = '{E12}/figs'  # E2-12: never the workspace figures", 1)
old = "delta_sweep_path = f'{M3_OUTPUT}/R3_delta_sweep_v1.csv'"
if f.count(old) != 1:
    sys.exit('STOP: delta-sweep input line not found exactly once in the figure script.')
f = f.replace(old, f"delta_sweep_path = '{E12}/out/R3_delta_sweep_E212.csv'  # E2-12")
for w in ['to_csv', 'json.dump', 'np.save']:
    if w in f:
        print(f'note: figure script contains "{w}"; check where it writes')
open('R3_Step05_E212_fig47.py', 'w').write(f)
print('ok  written R3_Step05_E212_fig47.py')
