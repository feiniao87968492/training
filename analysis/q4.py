"""Annual disclosure, temporal backtests, dense-model token accounting and diversity."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as student_t
from statsmodels.stats.diagnostic import acorr_ljungbox


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/q4'
SCALES = {'Parameters': 'parameters', 'Compute': 'training_compute_flop'}
MODELS = ('level5', 'trend', 'hinge2012', 'recent12', 'walk', 'drift')
DENSE = ['GPT-2 (1.5B)', 'GPT-3 175B (davinci)', 'GPT-NeoX-20B', 'OPT-175B',
         'BLOOM-176B', 'Chinchilla', 'LLaMA-65B', 'Llama 2-7B', 'Llama 2-70B',
         'Llama 3-70B', 'Llama 3.1-405B']
COLORS = {'Parameters': '#076361', 'Compute': '#914410'}


def load():
    source = ROOT / 'notable_ai_models(1950-2026).csv'
    assert sha256(source.read_bytes()).hexdigest() == '679630db44f803f71886b10b952a5c537aad622216bb683754c21b6f7cc6d2d9'
    frame = pd.read_csv(source)
    assert frame.shape == (1102, 62)
    return frame


def annual_series(frame):
    rows = []
    for year, cohort in frame[frame.publication_year >= 1990].groupby('publication_year'):
        paired = cohort[list(SCALES.values())].gt(0).all(axis=1)
        for metric, column in SCALES.items():
            observed = cohort.loc[cohort[column] > 0, column]
            missing = len(cohort) - len(observed)
            support = np.sort(observed)
            lower = np.median(np.r_[np.zeros(missing), support])
            upper = np.median(np.r_[support, np.repeat(np.inf, missing)])
            rows.append(dict(year=year, metric=metric, total=len(cohort), n=len(observed),
                             coverage=len(observed)/len(cohort), median=observed.median(),
                             maximum=observed.max(), paired_median=cohort.loc[paired, column].median(),
                             all_record_median_infimum=lower, all_record_median_supremum=upper))
    return pd.DataFrame(rows)


def design(years, name):
    years = np.atleast_1d(years)
    columns = [np.ones(len(years))]
    if name != 'level5':
        columns.append(years - 2012)
    if name == 'hinge2012':
        columns.append(np.maximum(years - 2012, 0))
    return np.column_stack(columns)


def forecast(cohort, name, origin, targets, measure='median'):
    training = cohort[cohort.year.le(origin) & cohort[measure].gt(0)]
    if name in ('walk', 'drift'):
        gaps = np.diff(training.year)
        levels = np.log10(training[measure].to_numpy())
        has_drift = name == 'drift'
        rate = (levels[-1] - levels[0]) / gaps.sum() if has_drift else 0.
        residuals = (np.diff(levels) - rate * gaps) / np.sqrt(gaps)
        degrees = len(residuals) - int(has_drift)
        sd = np.sqrt(residuals @ residuals / degrees)
        horizon = targets - training.year.iloc[-1]
        point = levels[-1] + rate * horizon
        width = student_t.ppf(.975, degrees) * sd * np.sqrt(horizon + has_drift * horizon**2 / gaps.sum())
        return (len(residuals), degrees, sd, rate, residuals), pd.DataFrame(dict(log_pred=point, log_lo=point-width, log_hi=point+width))
    if name in ('recent12', 'level5'):
        span = 12 if name == 'recent12' else 5
        training = training[training.year.gt(origin - span)]
    fitted = sm.OLS(np.log10(training[measure]), design(training.year, name)).fit()
    pred = fitted.get_prediction(design(targets, name)).summary_frame()
    diagnostics = (int(fitted.nobs), int(fitted.df_resid), np.sqrt(fitted.mse_resid), sum(fitted.params.iloc[1:]), fitted.resid.to_numpy())
    return diagnostics, pred[['mean', 'obs_ci_lower', 'obs_ci_upper']].set_axis(['log_pred', 'log_lo', 'log_hi'], axis=1)


def backtest(annual):
    def score(task):
        metric, cohort, name = task
        rows = []
        actual = cohort.set_index('year')['median']
        for origin in range(2015, 2022):
            years = np.arange(origin + 1, origin + 5)
            _, estimates = forecast(cohort, name, origin, years)
            for year, row in zip(years, estimates.to_dict('records')):
                truth = np.log10(actual.loc[year])
                rows.append(dict(metric=metric, model=name, origin=origin, year=year,
                                 horizon=year-origin, actual=truth, error=row['log_pred']-truth,
                                 covered=row['log_lo'] <= truth <= row['log_hi'], **row))
        return rows
    tasks = [(metric, cohort, name) for metric, cohort in annual.groupby('metric') for name in MODELS]
    with ThreadPoolExecutor(max_workers=6) as executor:
        rows = [row for batch in executor.map(score, tasks) for row in batch]
    rows = pd.DataFrame(rows)
    scores = rows.assign(abs_error=rows.error.abs()).groupby(['metric', 'model']).agg(
        mae=('abs_error', 'mean'), bias=('error', 'mean'), coverage=('covered', 'mean')).reset_index()
    scores['order'] = scores.model.map(MODELS.index)
    selected = scores.sort_values(['mae','order']).groupby('metric').first().model.to_dict()
    return rows, scores.drop(columns='order'), selected


def projections(annual, selected):
    rows, diagnostics = [], []
    for metric, cohort in annual.groupby('metric'):
        scenarios = [('main', 2026, 'median', selected[metric]), ('omit2026', 2025, 'median', selected[metric]),
                     ('paired', 2026, 'paired_median', selected[metric]), ('maximum', 2026, 'maximum', selected[metric])]
        for name in MODELS:
            if name != selected[metric]:
                scenarios.append(('alternative_' + name, 2026, 'median', name))
        for label, origin, measure, name in scenarios:
            fitted, result = forecast(cohort, name, origin, np.arange(2027, 2031), measure)
            for year, values in zip(range(2027,2031), result.to_dict('records')):
                rows.append(dict(metric=metric, model=name, scenario=label, year=year,
                                 point=10**values['log_pred'], lower=10**values['log_lo'], upper=10**values['log_hi'], **values))
            if label == 'main':
                count, degrees, sd, slope, residuals = fitted
                diagnostics.append(dict(metric=metric, n=count, df=degrees,
                                        residual_sd=sd, slope_latest=slope,
                                        ljung_box_lag2_p=acorr_ljungbox(residuals, lags=[2], return_df=True).lb_pvalue.iloc[0]))
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def tokens(frame):
    dense = frame[frame.model.isin(DENSE)].copy()
    assert len(dense) == len(DENSE) and not dense.is_finetune.any() and (dense[list(SCALES.values())] > 0).all().all()
    dense['processed_estimate'] = dense.training_compute_flop / (6 * dense.parameters)
    dense['estimate_to_reported'] = dense.processed_estimate / dense.training_dataset_size
    return dense[['model','publication_year','parameters','training_compute_flop','training_dataset_size',
                  'processed_estimate','estimate_to_reported']].sort_values('publication_year')


def geographic(frame):
    totals = Counter()
    for labels in frame.countries.fillna('Unknown'):
        places = {label.strip() for label in labels.split(';') if label.strip()}
        for place in places:
            totals[place] += 1 / len(places)
    counts = pd.DataFrame({'fractional': totals, 'primary':frame.primary_country.fillna('Unknown').value_counts()}).fillna(0)
    assert np.allclose(counts.sum(), len(frame))
    return counts.rename_axis('geography').reset_index().sort_values('fractional', ascending=False)


def trend_figure(annual, forecasts):
    fig, axes = plt.subplots(2, 2, figsize=(9,5.4), sharex=True, height_ratios=[3,1], layout='constrained')
    parts = []
    for pos, (metric, color) in enumerate(COLORS.items()):
        data = annual[annual.metric.eq(metric)].copy()
        result = forecasts[forecasts.metric.eq(metric) & forecasts.scenario.eq('main')].copy()
        top, bottom = axes[:, pos]
        top.plot(data.year, np.log10(data['median']), '.-', color=color, label='Reported median', lw=1.4)
        top.plot(data.year, np.log10(data.maximum), color='0.55', ls=':', label='Reported maximum', lw=1.3)
        top.plot(result.year, result.log_pred, 'o--', color=color, markersize=3, label='Forecast')
        top.fill_between(result.year.to_numpy(), result.log_lo.to_numpy(), result.log_hi.to_numpy(), color=color, alpha=.18, label='95% PI')
        top.set(title=metric, ylabel='log10 ' + ('count' if metric=='Parameters' else 'FLOP'))
        top.legend(fontsize=7, loc='upper left', ncol=2)
        bottom.bar(data.year, data.coverage, color=color, width=.8)
        bottom.set(ylabel='Coverage', ylim=(0,1.05), xlabel='Publication year', yticks=[0,.5,1])
        for axis in [top,bottom]:
            axis.spines[['right','top']].set_visible(False)
            axis.axvline(2026.5, lw=.7, color='0.5')
        parts.append(pd.concat([data, result], ignore_index=True))
    fig.savefig(OUT/'scales.png', dpi=300)
    plt.close(fig)
    pd.concat(parts, ignore_index=True).to_csv(OUT/'scales.csv',index=False)
    (OUT/'scales.meta.json').write_text(json.dumps({'source':'analysis/q4.py', 'dpi':300, 'x':'publication year',
        'y_top':'base-10 order of magnitude', 'y_bottom':'nonmissing positive count / all records of year',
        'interval':'pointwise 95% conditional prediction interval', 'snapshot':'2026-11-10'}, indent=2), encoding='utf-8')


def sensitivity_figure(forecasts, diagnostics):
    steps = np.arange(-10, 11, 5)
    rates = diagnostics.set_index('metric').slope_latest
    baseline = forecasts.query("scenario == 'main' and year == 2030").set_index('metric')
    horizon = 2030 - 2026
    rows = []
    for metric in ('Compute', 'Parameters'):
        rate = rates[metric]
        level = 10 ** (baseline.at[metric, 'log_pred'] - horizon * rate)
        for level_shift in steps:
            for rate_shift in steps:
                ratio = (1 + level_shift / 100) * 10 ** (horizon * rate * rate_shift / 100)
                rows.append(dict(metric=metric, model=baseline.at[metric, 'model'], level_2026=level,
                                 rate_dex=rate, level_shift_pct=level_shift, rate_shift_pct=rate_shift,
                                 forecast_2030=baseline.at[metric, 'point'] * ratio, change_pct=100 * (ratio - 1),
                                 rate_elasticity=horizon * rate * np.log(10)))
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT/'sensitivity.csv', index=False, float_format='%.12g')
    palette = LinearSegmentedColormap.from_list('changes', ['#802f0c', '#fdfbf6', '#004f4b'])
    norm = TwoSlopeNorm(vmin=-55, vcenter=0, vmax=105)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), layout='constrained')
    labels = [f'{shift:+d}%' if shift else '0%' for shift in steps]
    panels = [('Compute', 'A   Training compute'), ('Parameters', 'B   Parameter count')]
    for axis, (metric, title) in zip(axes, panels):
        values = grid[grid.metric.eq(metric)].pivot(index='level_shift_pct', columns='rate_shift_pct',
                                                   values='change_pct').to_numpy()
        heatmap = axis.imshow(values, origin='lower', cmap=palette, norm=norm, aspect='auto')
        axis.set_xticks(range(len(steps)), labels)
        axis.set_yticks(range(len(steps)), labels)
        axis.set_title(title, loc='left', fontsize=12, weight='bold', pad=9)
        axis.set_xlabel('Change in annual log growth rate')
        axis.tick_params(length=0, pad=5, labelsize=9)
        axis.spines[:].set_visible(False)
        for (row, column), change in np.ndenumerate(values):
            center = steps[row] == steps[column] == 0
            color = 'white' if norm(change) < .20 or norm(change) > .80 else '#101c24'
            axis.text(column, row, '0.0' if center else f'{change:+.1f}', ha='center', va='center',
                      color=color, fontsize=10, weight='bold' if center else 'normal')
            if center:
                axis.add_patch(Rectangle((column-.5, row-.5), 1, 1, fill=False, ec='#182b33', lw=1.4))
    axes[0].set_ylabel('Change in 2026 level')
    bar = fig.colorbar(heatmap, ax=axes, orientation='horizontal', aspect=48, shrink=.76, pad=.05)
    bar.outline.set_visible(False)
    bar.ax.set_xscale('linear')
    bar.set_ticks([-50, -25, 0, 25, 50, 75, 100])
    bar.ax.tick_params(labelsize=9, length=3)
    bar.set_label('Change in the 2030 forecast (%)')
    fig.savefig(OUT/'sensitivity.pdf', metadata={'CreationDate': None})
    plt.close(fig)
    (OUT/'sensitivity.meta.json').write_text(json.dumps({
        'source': 'analysis/q4.py', 'inputs': ['forecast.csv', 'diagnostics.csv'],
        'x': 'relative change in annual log10 growth rate (%)',
        'y': 'relative change in 2026 level (fitted compute, observed parameters) (%)',
        'color': 'percentage change from the selected 2030 forecast',
        'design': 'deterministic joint perturbations, no refitting or probability weights'
    }, indent=2), encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load()
    annual = annual_series(frame)
    errors, scores, selected = backtest(annual)
    estimates, diagnostics = projections(annual, selected)
    holdout_rows = []
    for metric, cohort in annual.groupby('metric'):
        _, test = forecast(cohort, selected[metric], 2025, np.array([2026]))
        truth = np.log10(cohort.loc[cohort.year.eq(2026), 'median'].item())
        row = test.iloc[0].to_dict()
        holdout_rows.append(dict(metric=metric, model=selected[metric], year=2026, actual=truth,
                                 error=row['log_pred']-truth, **row))
    dense, places = tokens(frame), geographic(frame)
    for name, table in [('annual', annual), ('backtests', errors), ('scores', scores), ('forecast', estimates),
                        ('diagnostics', diagnostics), ('dense_tokens', dense), ('geography', places),
                        ('partial_year_holdout', pd.DataFrame(holdout_rows))]:
        table.to_csv(OUT / (name + '.csv'),index=False)
    trend_figure(annual, estimates)
    sensitivity_figure(estimates, diagnostics)
    print(scores.to_string(index=False), diagnostics.to_string(index=False), sep='\n')
    print(estimates.loc[estimates.year.eq(2030), ['metric','scenario','point','lower','upper']].to_string(index=False))


if __name__ == '__main__':
    main()
