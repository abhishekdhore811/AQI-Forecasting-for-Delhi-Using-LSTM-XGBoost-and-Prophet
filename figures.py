import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'legend.frameon': False})
W = 174 / 25.4
C = {'Persistence': '#666666', 'Prophet-X': '#f47230', 'XGBoost': '#257de0', 'LSTM': '#00b894', 'Observed': '#191919'}
M = {'Persistence': 's', 'Prophet-X': '^', 'XGBoost': 'o', 'LSTM': 'D'}
LS = {'Persistence': ':', 'Prophet-X': '-.', 'XGBoost': '-', 'LSTM': '--'}
r = json.load(open('results.json')); P = np.load('preds.npz')
s = pd.read_csv('delhi_hourly.csv', parse_dates=['ts'], index_col='ts')['aqi'].interpolate()
bands = [(0, 50, 'Good'), (50, 100, 'Satisfactory'), (100, 200, 'Moderate'), (200, 300, 'Poor'), (300, 400, 'Very poor'), (400, 500, 'Severe')]
def save(fig, n):
    fig.savefig(f'out/Fig{n}.png', dpi=600, bbox_inches='tight'); fig.savefig(f'out/Fig{n}.tif', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'}); plt.close(fig)

# Fig1 series + split
fig, ax = plt.subplots(figsize=(W, 2.6))
for lo, hi, nm in bands:
    ax.axhline(hi, color='#bbbbbb', lw=0.5, ls=(0, (2, 2)), zorder=0)
    if hi < 500: ax.text(pd.Timestamp('2026-12-01'), hi - 25, nm, fontsize=6.5, color='#666666', va='center')
ax.text(pd.Timestamp('2026-12-01'), 425, 'Severe', fontsize=6.5, color='#666666', va='center')
ax.plot(s.index, s.values, lw=0.6, color='#191919')
for a, b, lab in [('2026-01-01', '2026-09-01', 'Training (Jan–Aug)'), ('2026-09-01', '2026-10-01', 'Validation (Sep)'), ('2026-10-01', '2026-12-01', 'Test (Oct–Nov)')]:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color={'Training (Jan–Aug)': '#ffffff', 'Validation (Sep)': '#eeeeee', 'Test (Oct–Nov)': '#dddddd'}[lab], zorder=-1)
    ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, 470, lab.replace(' (', '\n('), ha='center', va='center', fontsize=6.5, color='#191919')
ax.set_ylim(0, 500); ax.set_xlim(s.index[0], pd.Timestamp('2026-12-01')); ax.set_ylabel('AQI (CPCB NAQI)')
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b')); save(fig, 1)

# Fig2 (a) monthly box (b) diurnal profile
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={'width_ratios': [1.5, 1]})
mons = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov']
a1.boxplot([s[s.index.month == m].values for m in range(1, 12)], tick_labels=mons, widths=0.55, showfliers=False,
           medianprops=dict(color='#257de0', lw=1.5), boxprops=dict(lw=0.7), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
a1.set_ylabel('AQI'); a1.set_title('a', loc='left', fontweight='bold')
seas = {'Winter (Jan–Feb)': [1, 2], 'Summer (Mar–May)': [3, 4, 5], 'Monsoon (Jun–Sep)': [6, 7, 8, 9], 'Post-monsoon (Oct–Nov)': [10, 11]}
sc = ['#257de0', '#f47230', '#00b894', '#6a4ce2']; mk = ['o', 's', '^', 'D']
for (nm, ms), c, m in zip(seas.items(), sc, mk):
    d = s[s.index.month.isin(ms)]; prof = d.groupby(d.index.hour).mean(); an = prof - prof.mean()
    a2.plot(prof.index, an.values, color=c, lw=1.5, marker=m, markersize=3, markevery=3, label=nm)
a2.axhline(0, color='#999999', lw=0.6); a2.set_xlabel('Hour of day (IST)'); a2.set_ylabel('Departure from seasonal mean AQI')
a2.set_xticks([0, 6, 12, 18, 23]); a2.legend(fontsize=6.5, loc='upper left'); a2.set_title('b', loc='left', fontweight='bold')
fig.tight_layout(); save(fig, 2)

# Fig3 (a) RMSE vs horizon (b) skill vs persistence
H = [1, 6, 12, 24]; T = r['table']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.6))
for mname in ['Persistence', 'Prophet-X', 'XGBoost', 'LSTM']:
    a1.plot(H, [T[f'{mname}|{h}']['RMSE'] for h in H], color=C[mname], marker=M[mname], ls=LS[mname], lw=1.5, markersize=5, label=mname)
    if mname != 'Persistence':
        a2.plot(H, [100 * (1 - T[f'{mname}|{h}']['RMSE'] / T[f'Persistence|{h}']['RMSE']) for h in H], color=C[mname], marker=M[mname], ls=LS[mname], lw=1.5, markersize=5, label=mname)
a1.set_xticks(H); a1.set_xlabel('Forecast horizon (h)'); a1.set_ylabel('RMSE (AQI units)'); a1.legend(fontsize=7); a1.set_title('a', loc='left', fontweight='bold')
a2.axhline(0, color='#666666', lw=0.8); a2.set_xticks(H); a2.set_xlabel('Forecast horizon (h)'); a2.set_ylabel('RMSE skill vs persistence (%)')
a2.legend(fontsize=7); a2.set_title('b', loc='left', fontweight='bold'); fig.tight_layout(); save(fig, 3)

# Fig4 test-period traces h=6 and h=24
idx = s.index; TEST0 = idx.get_loc(pd.Timestamp('2026-10-01'))
fig, axs = plt.subplots(2, 1, figsize=(W, 4.2), sharex=True)
for ax, h, lab in zip(axs, [6, 24], 'ab'):
    tt = idx[TEST0:]
    ax.plot(tt, s.values[TEST0:], color=C['Observed'], lw=1.2, label='Observed')
    for mname in ['Prophet-X', 'XGBoost', 'LSTM']:
        ax.plot(tt, P[f'{mname}|{h}'], color=C[mname], lw=0.8, ls=LS[mname], label=mname)
    ax.set_ylabel('AQI'); ax.set_title(f'{lab}', loc='left', fontweight='bold', y=1.0); ax.text(0.01, 0.92, f'{h}-h-ahead forecasts', transform=ax.transAxes, fontsize=7.5)
axs[0].legend(ncol=4, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.02)); axs[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b'))
fig.tight_layout(); save(fig, 4)

# Fig5 XGBoost feature importance h=6 and h=24
fig, axs = plt.subplots(1, 2, figsize=(W, 2.6))
nice = lambda k: 'Current AQI (t)' if k == 'lag0' else {'d1': 'ΔAQI (1 h)', 'd6': 'ΔAQI (6 h)', 'd24': 'ΔAQI (24 h)', 'mean6': 'Mean AQI (last 6 h)', 'mean24': 'Mean AQI (last 24 h)', 'std24': 'SD AQI (last 24 h)'}.get(k, k.replace('lag', 'AQI lag ') + ' h' if k.startswith('lag') else k)
for ax, h, lab in zip(axs, ['6', '24'], 'ab'):
    f = r['fi'][h]; tot = sum(f.values()); top = sorted(f.items(), key=lambda x: -x[1])[:8][::-1]
    ax.barh([nice(k) for k, _ in top], [100 * v / tot for _, v in top], color='#257de0', height=0.6)
    ax.set_xlabel('Share of total gain (%)'); ax.set_title(f'{lab}  {h}-h horizon', loc='left', fontweight='bold'); ax.grid(axis='y', visible=False)
fig.tight_layout(); save(fig, 6)

# Fig6 RMSE by observed AQI category, h=24
cats = list(r['by_cat_h24'].keys()); x = np.arange(len(cats)); w = 0.2
fig, ax = plt.subplots(figsize=(W * 0.75, 2.6))
hatch = {'Persistence': '', 'Prophet-X': '///', 'XGBoost': '', 'LSTM': '\\\\\\'}
for i, mname in enumerate(['Persistence', 'Prophet-X', 'XGBoost', 'LSTM']):
    ax.bar(x + (i - 1.5) * w, [r['by_cat_h24'][c][mname] for c in cats], w * 0.9, color=C[mname], hatch=hatch[mname], edgecolor='white', lw=0, label=mname)
ax.set_xticks(x); ax.set_xticklabels([f"{c}\n(n = {r['by_cat_h24'][c]['n']})" for c in cats]); ax.set_ylabel('RMSE (AQI units)')
ax.legend(fontsize=7, ncol=2); ax.grid(axis='x', visible=False); fig.tight_layout(); save(fig, 5)

# path comparison for prophet-U vs persistence over same daily origins
pu_t, pu_p, pu_k = P['pu_t'], P['pu_p'], P['pu_k']
print('done')
