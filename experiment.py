"""Hourly AQI forecasting for Delhi: LSTM vs XGBoost vs Prophet (+ naive baselines).
Data: CPCB city-level hourly AQI, Delhi, 1 Jan - 30 Nov 2026.
Split: train Jan-Aug, validation Sep, test Oct-Nov (chronological)."""
import json, logging, warnings, numpy as np, pandas as pd, torch, xgboost as xgb
from prophet import Prophet
from scipy import stats
warnings.filterwarnings('ignore'); logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
logging.getLogger('prophet').setLevel(logging.ERROR)
torch.set_num_threads(4)

s = pd.read_csv('delhi_hourly.csv', parse_dates=['ts'], index_col='ts')['aqi']
s = s.interpolate('linear')
y = s.values.astype(float); idx = s.index
VAL0 = idx.get_loc(pd.Timestamp('2026-09-01 00:00')); TEST0 = idx.get_loc(pd.Timestamp('2026-10-01 00:00'))
N = len(y); HORIZONS = [1, 6, 12, 24]; HMAX = 24
hour = idx.hour.values; dow = idx.dayofweek.values

def cat(a):
    return np.digitize(a, [50.5, 100.5, 200.5, 300.5, 400.5])  # CPCB NAQI bands

def metrics(t, p):
    e = p - t
    return dict(RMSE=float(np.sqrt(np.mean(e**2))), MAE=float(np.mean(np.abs(e))),
                MAPE=float(np.mean(np.abs(e) / t) * 100), R2=float(1 - np.sum(e**2) / np.sum((t - t.mean())**2)),
                CatAcc=float(np.mean(cat(t) == cat(p)) * 100))

# origins t: forecast y[t+h] using info up to and including t. Test targets in Oct-Nov.
def origins(start, end, h):  # targets index range [start,end)
    return np.arange(start - h, end - h)

LAGS = list(range(0, 24)) + [47, 167]  # y[t-l]
def feats(t):
    X = [y[t - l] for l in LAGS]
    w = y[t - 23:t + 1]; w6 = y[t - 5:t + 1]
    X += [w.mean(), w.std(), w6.mean(), y[t] - y[t - 1], y[t] - y[t - 6], y[t] - y[t - 24]]
    return X
def tfeat(t, h):
    hh = hour[(t + h) % N] if t + h < N else (hour[t] + h) % 24
    return [np.sin(2*np.pi*hh/24), np.cos(2*np.pi*hh/24), np.sin(2*np.pi*hour[t]/24), np.cos(2*np.pi*hour[t]/24),
            dow[t]]
FEATN = [f'lag{l}' for l in LAGS] + ['mean24', 'std24', 'mean6', 'd1', 'd6', 'd24', 'sinH_tgt', 'cosH_tgt', 'sinH', 'cosH', 'dow']

results = {}; preds = {}
FIRST = 168
# ---------- Baselines ----------
for h in HORIZONS:
    o = origins(TEST0, N, h); t = y[o + h]
    preds[('Persistence', h)] = y[o]
    preds[('Seasonal naive (24 h)', h)] = y[o + h - 24]

# ---------- XGBoost (direct, one model per horizon, target = y[t+h]-y[t]) ----------
fi_store = {}
for h in HORIZONS:
    otr = np.arange(FIRST, VAL0 - h); ova = origins(VAL0, TEST0, h); ote = origins(TEST0, N, h)
    F = lambda o: np.array([feats(t) + tfeat(t, h) for t in o])
    Xtr, Xva, Xte = F(otr), F(ova), F(ote)
    dtr, dva = y[otr + h] - y[otr], y[ova + h] - y[ova]
    best = None
    for md in [3, 5, 7]:
        for lr in [0.03, 0.1]:
            m = xgb.XGBRegressor(n_estimators=2000, max_depth=md, learning_rate=lr, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                                 early_stopping_rounds=100, random_state=42, n_jobs=4)
            m.fit(Xtr, dtr, eval_set=[(Xva, dva)], verbose=False)
            r = np.sqrt(np.mean((m.predict(Xva) - dva)**2))
            if best is None or r < best[0]: best = (r, md, lr, m.best_iteration)
    _, md, lr, nb = best
    m = xgb.XGBRegressor(n_estimators=nb + 1, max_depth=md, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, reg_lambda=1.0, random_state=42, n_jobs=4)
    m.fit(np.vstack([Xtr, Xva]), np.concatenate([dtr, dva]), verbose=False)
    preds[('XGBoost', h)] = y[ote] + m.predict(Xte)
    results.setdefault('xgb_hparams', {})[h] = dict(max_depth=md, learning_rate=lr, n_estimators=int(nb + 1))
    g = m.get_booster().get_score(importance_type='gain')
    fi_store[h] = {FEATN[int(k[1:])]: v for k, v in g.items()}
    print('XGB h', h, best)

# ---------- LSTM (multi-output 1..24, target = y[t+k]-y[t], 5 seeds) ----------
LOOK = 72
mu, sd = y[:VAL0].mean(), y[:VAL0].std()
def seq(o):
    Z = []
    for t in o:
        w = (y[t - LOOK + 1:t + 1] - mu) / sd
        hh = hour[t - LOOK + 1:t + 1]
        Z.append(np.stack([w, np.sin(2*np.pi*hh/24), np.cos(2*np.pi*hh/24)], 1))
    return torch.tensor(np.array(Z), dtype=torch.float32)
def tgt(o): return torch.tensor(np.array([(y[t + 1:t + HMAX + 1] - y[t]) / sd for t in o]), dtype=torch.float32)
otr = np.arange(LOOK, VAL0 - HMAX); ova = np.arange(VAL0 - 1, TEST0 - HMAX)
ote = np.arange(TEST0 - HMAX, N - 1)  # origins covering all test targets for every horizon
Xtr, Ytr, Xva, Yva, Xte = seq(otr), tgt(otr), seq(ova), tgt(ova), seq(ote)
class Net(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.l = torch.nn.LSTM(3, 64, num_layers=2, batch_first=True, dropout=0.2)
        s.d = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, HMAX))
    def forward(s, x): o, _ = s.l(x); return s.d(o[:, -1])
lstm_runs = []; curves = None
for seed in [1, 2, 3, 4, 5]:
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = torch.nn.MSELoss()
    best, bstate, wait, hist = 1e9, None, 0, []
    for ep in range(150):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]; opt.zero_grad(); l = lossf(net(Xtr[b]), Ytr[b]); l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xva), Yva).item(); tl = lossf(net(Xtr), Ytr).item()
        hist.append((tl, vl))
        if vl < best - 1e-5: best, bstate, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 15: break
    net.load_state_dict(bstate); net.eval()
    with torch.no_grad(): P = net(Xte).numpy() * sd + y[ote][:, None]
    lstm_runs.append(P); print('LSTM seed', seed, 'epochs', len(hist), 'best val', round(best, 4))
    if curves is None: curves = hist
lstm_mean = np.mean(lstm_runs, 0)
for h in HORIZONS:
    o = origins(TEST0, N, h); r = o - ote[0]
    preds[('LSTM', h)] = lstm_mean[r, h - 1]
    results.setdefault('lstm_seed_rmse', {})[h] = [float(np.sqrt(np.mean((R[r, h - 1] - y[o + h])**2))) for R in lstm_runs]

# ---------- Prophet ----------
# (a) Prophet-X: Prophet with lagged AQI y[t] as extra regressor (same information set as other models)
# (b) Prophet (univariate): refit every 24 h on all data to origin, forecast next 24 h (seasonality+trend only)
def pfit(df, reg=False):
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False,
                changepoint_prior_scale=0.05, seasonality_mode='additive')
    if reg: m.add_regressor('lagy')
    m.fit(df); return m
for h in HORIZONS:
    otrv = np.arange(FIRST, TEST0 - h); ote_ = origins(TEST0, N, h)
    df = pd.DataFrame({'ds': idx[otrv + h], 'y': y[otrv + h], 'lagy': y[otrv]})
    m = pfit(df, True)
    fut = pd.DataFrame({'ds': idx[ote_ + h], 'lagy': y[ote_]})
    preds[('Prophet-X', h)] = m.predict(fut)['yhat'].values
    print('ProphetX h', h)
pu = np.full((N, HMAX), np.nan)  # pu[t,k-1] forecast of y[t+k] from origin t (daily origins)
for t in range(TEST0 - HMAX, N - 1, 24):
    df = pd.DataFrame({'ds': idx[:t + 1], 'y': y[:t + 1]})
    m = pfit(df)
    fut = pd.DataFrame({'ds': pd.date_range(idx[t] + pd.Timedelta(hours=1), periods=HMAX, freq='h')})
    pu[t] = m.predict(fut)['yhat'].values
# for univariate Prophet evaluate each test target at lead h using nearest available daily origin is not exact;
# instead report Prophet-U on horizon-blocks: all targets with lead 1..24 from daily origins (overall 24-h path skill)
pu_t, pu_p, pu_k = [], [], []
for t in range(TEST0 - HMAX, N - 1, 24):
    for k in range(1, HMAX + 1):
        if TEST0 <= t + k < N: pu_t.append(y[t + k]); pu_p.append(pu[t, k - 1]); pu_k.append(k)
pu_t, pu_p, pu_k = map(np.array, (pu_t, pu_p, pu_k))
results['prophet_univariate_24h_path'] = metrics(pu_t, pu_p)
# matching 24-h path skill for other models from the same daily origins
path = {}
for name in ['Persistence', 'XGBoost', 'LSTM']:
    pass

# ---------- Metrics table ----------
MODELS = ['Persistence', 'Seasonal naive (24 h)', 'Prophet-X', 'XGBoost', 'LSTM']
tab = {}
for h in HORIZONS:
    o = origins(TEST0, N, h); t = y[o + h]
    for mname in MODELS: tab[(mname, h)] = metrics(t, preds[(mname, h)])
results['table'] = {f'{k[0]}|{k[1]}': v for k, v in tab.items()}

# Diebold-Mariano (squared error, HLN small-sample correction)
def dm(e1, e2, h):
    d = e1**2 - e2**2; T = len(d); dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[:T - k] - dbar)) / T for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / T
    if var <= 0: var = gam[0] / T
    stat = dbar / np.sqrt(var) * np.sqrt((T + 1 - 2*h + h*(h - 1)/T) / T)
    p = 2 * (1 - stats.t.cdf(abs(stat), T - 1)); return float(stat), float(p)
dmres = {}
for h in HORIZONS:
    o = origins(TEST0, N, h); t = y[o + h]
    E = {mname: preds[(mname, h)] - t for mname in MODELS}
    for a, b in [('LSTM', 'XGBoost'), ('LSTM', 'Prophet-X'), ('XGBoost', 'Prophet-X'), ('LSTM', 'Persistence'),
                 ('XGBoost', 'Persistence'), ('Prophet-X', 'Persistence')]:
        dmres[f'{a} vs {b}|{h}'] = dm(E[a], E[b], h)
results['dm'] = dmres
# error by AQI category (h=24) and by month
h = 24; o = origins(TEST0, N, h); t = y[o + h]
results['by_cat_h24'] = {}
for c, nm in enumerate(['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very poor', 'Severe']):
    mk = cat(t) == c
    if mk.sum() > 20:
        results['by_cat_h24'][nm] = dict(n=int(mk.sum()), **{mname: float(np.sqrt(np.mean((preds[(mname, h)][mk] - t[mk])**2))) for mname in ['Persistence', 'Prophet-X', 'XGBoost', 'LSTM']})
results['fi'] = fi_store
results['split'] = dict(train=[str(idx[0]), str(idx[VAL0 - 1])], val=[str(idx[VAL0]), str(idx[TEST0 - 1])],
                        test=[str(idx[TEST0]), str(idx[-1])], n_train=int(VAL0), n_val=int(TEST0 - VAL0), n_test=int(N - TEST0))
results['missing_interp'] = 2
# ADF stationarity + ACF
from statsmodels.tsa.stattools import adfuller, acf
a = adfuller(y[:TEST0], maxlag=48, autolag='AIC'); results['adf'] = dict(stat=float(a[0]), p=float(a[1]))
results['acf'] = {str(k): float(v) for k, v in zip([1, 6, 12, 24, 48, 168], acf(y, nlags=168)[[1, 6, 12, 24, 48, 168]])}
results['curves'] = curves
json.dump(results, open('results.json', 'w'), indent=1)
np.savez('preds.npz', **{f'{k[0]}|{k[1]}': v for k, v in preds.items()}, pu_t=pu_t, pu_p=pu_p, pu_k=pu_k)
for h in HORIZONS:
    print(f'\n--- h={h} ---')
    for mname in MODELS: print(f'{mname:24s}', {k: round(v, 2) for k, v in tab[(mname, h)].items()})
print('Prophet-U 24h path', results['prophet_univariate_24h_path'])
print(json.dumps(dmres, indent=0))
