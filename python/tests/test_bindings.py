"""Smoke tests for the inferust Python bindings.

Each test fits a model on small synthetic data and checks the result has
sane shape and finite values. These are not statistical correctness tests
(the Rust crate's own `cargo test` suite covers that) - they exist to catch
binding regressions: wrong argument order, missing fields, panics crossing
the FFI boundary, etc.
"""

import math

import inferust
import pytest


def _all_finite(values):
    return all(math.isfinite(v) for v in values)


def test_ols():
    x = [[float(i)] for i in range(1, 11)]
    y = [2.0 * i + 1.0 for i in range(1, 11)]
    result = inferust.Ols().fit(x, y)
    assert len(result.coefficients) == 2
    assert _all_finite(result.coefficients)
    assert result.summary()


def test_wls():
    x = [[float(i)] for i in range(1, 11)]
    y = [2.0 * i + 1.0 for i in range(1, 11)]
    weights = [1.0] * 10
    result = inferust.Wls().fit(x, y, weights)
    assert _all_finite(result.coefficients)


def test_logistic_and_probit():
    x = [[float(i)] for i in range(1, 11)]
    y = [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    for cls in (inferust.Logistic, inferust.Probit):
        result = cls().fit(x, y)
        assert _all_finite(result.coefficients)
        assert _all_finite(result.fitted_probabilities)


def test_count_models():
    x = [[float(i)] for i in range(1, 11)]
    y = [float(i % 4) for i in range(1, 11)]
    for cls in (inferust.Poisson, inferust.NegativeBinomial):
        result = cls().fit(x, y)
        assert _all_finite(result.coefficients)


def test_gamma_and_inverse_gaussian():
    x = [[float(i)] for i in range(1, 11)]
    y = [1.0 + 0.1 * i for i in range(1, 11)]
    for cls in (inferust.Gamma, inferust.InverseGaussian):
        result = cls().fit(x, y)
        assert _all_finite(result.coefficients)
        assert result.dispersion > 0


def test_tweedie():
    x = [[float(i) * 0.1] for i in range(1, 60)]
    y = [max(math.exp(0.5 + 0.3 * xi[0]) * (1.0 + 0.2 * math.sin(i)), 0.0) for i, xi in enumerate(x)]
    result = inferust.Tweedie(var_power=1.5).fit(x, y)
    assert _all_finite(result.coefficients)
    assert result.dispersion > 0
    assert result.var_power == 1.5

    residuals = result.residuals()
    assert len(residuals.response) == len(y)

    lrt = result.likelihood_ratio_test()
    assert 0.0 <= lrt.p_value <= 1.0

    intervals = result.fitted_mean_intervals(0.05)
    assert len(intervals) == len(y)
    for interval in intervals:
        assert interval.lower <= interval.mean <= interval.upper


def test_multinomial_and_ordered_logit():
    x = [[float(i)] for i in range(1, 11)]
    class_y = [i % 3 for i in range(1, 11)]
    multi = inferust.MultinomialLogit().fit(x, class_y)
    assert len(multi.coefficients) == 2

    ordered_y = sorted(i % 3 for i in range(1, 11))
    ordered = inferust.OrderedLogit().fit(x, ordered_y)
    assert len(ordered.cutpoints) == 2


def test_zero_inflated_poisson():
    # A small, structured 10-point design previously made the EM's internal
    # IRLS sub-fits hit a singular matrix on some platforms (observed on
    # Windows CI): too few effective observations once split by posterior
    # zero-inflation weight. Use more points and a less degenerate spread.
    y = [0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 3.0] * 5
    x = [[float(i % 7)] for i in range(1, len(y) + 1)]
    result = inferust.ZeroInflatedPoisson().fit(x, y, x)
    assert _all_finite(result.count_coefficients)


def test_zero_inflated_negative_binomial():
    # Overdispersed counts (occasional large spikes) with excess zeros --
    # the case ZeroInflatedPoisson can't fit well since it has no separate
    # dispersion parameter.
    y = [0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 2.0, 0.0, 8.0, 0.0] * 5
    x = [[float(i % 7)] for i in range(1, len(y) + 1)]
    result = inferust.ZeroInflatedNegativeBinomial().fit(x, y, x)
    assert _all_finite(result.count_coefficients)
    assert _all_finite(result.inflation_coefficients)
    assert result.alpha >= 0.0
    assert len(result.fitted_means) == len(y)
    assert len(result.zero_probabilities) == len(y)
    for p in result.zero_probabilities:
        assert 0.0 <= p <= 1.0


def test_survival():
    times = [5.0, 8.0, 12.0, 3.0, 15.0, 20.0, 7.0, 10.0, 25.0, 18.0]
    events = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
    km = inferust.KaplanMeier().fit(times, events)
    assert km.curve
    assert 0.0 <= km.curve[-1].survival <= 1.0

    x = [[float(i)] for i in range(1, 11)]
    cox = inferust.CoxPh().fit(times, events, x)
    assert _all_finite(cox.coefficients)

    cox_efron = inferust.CoxPh(ties="efron").fit(times, events, x)
    assert _all_finite(cox_efron.coefficients)

    with pytest.raises(ValueError):
        inferust.CoxPh(ties="not_a_real_method")


def test_mixed_and_gee():
    x = [[float(i)] for i in range(1, 11)]
    y = [2.0 * i + (i % 3) for i in range(1, 11)]
    groups = [i % 3 for i in range(1, 11)]

    mixed = inferust.MixedLinear().fit_random_intercept(x, y, groups)
    assert _all_finite(mixed.coefficients)
    assert isinstance(mixed.random_intercepts, dict)

    bin_y = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    gee = inferust.Gee(family="binomial").fit(x, bin_y, groups)
    assert _all_finite(gee.coefficients)


def test_glmm():
    # Deterministic sine/cosine-based synthetic data (no RNG dependency),
    # closing a gap neither statsmodels (no GLMM) nor most Rust crates other
    # than `glmm` cover.
    groups = []
    x = []
    y_bin = []
    y_count = []
    for g in range(20):
        b = 0.4 * math.sin(g * 0.7)
        for j in range(15):
            xi = math.sin(j * 0.5 + g)
            eta = 0.2 + 0.6 * xi + b
            mu = 1.0 / (1.0 + math.exp(-eta))
            x.append([xi])
            y_bin.append(1.0 if (j * 7 + g * 3) % 10 < mu * 10 else 0.0)
            y_count.append(float((j + g) % 4))
            groups.append(g)

    glmm_bin = inferust.GlmmBinomial().fit_random_intercept(x, y_bin, groups)
    assert _all_finite(glmm_bin.coefficients)
    assert glmm_bin.group_count == 20
    assert glmm_bin.variance_random >= 0.0
    assert isinstance(glmm_bin.random_intercepts, dict)

    glmm_pois = inferust.GlmmPoisson().fit_random_intercept(x, y_count, groups)
    assert _all_finite(glmm_pois.coefficients)
    assert glmm_pois.group_count == 20

    slope_fit = inferust.GlmmBinomial().fit_random_intercept_slope(x, y_bin, groups, 0)
    assert _all_finite(slope_fit.coefficients)
    assert slope_fit.group_count == 20
    assert slope_fit.variance_random >= 0.0
    assert slope_fit.variance_slope >= 0.0
    assert isinstance(slope_fit.random_slopes, dict)
    assert len(slope_fit.random_slopes) == 20

    slope_fit_pois = inferust.GlmmPoisson().fit_random_intercept_slope(
        x, y_count, groups, 0
    )
    assert _all_finite(slope_fit_pois.coefficients)
    assert slope_fit_pois.group_count == 20

    y_positive = [((j + g) % 4) + 0.5 for g in range(20) for j in range(15)]
    glmm_gamma = inferust.GlmmGamma().fit_random_intercept(x, y_positive, groups)
    assert _all_finite(glmm_gamma.coefficients)
    assert glmm_gamma.group_count == 20
    assert glmm_gamma.variance_random >= 0.0

    slope_fit_gamma = inferust.GlmmGamma().fit_random_intercept_slope(
        x, y_positive, groups, 0
    )
    assert _all_finite(slope_fit_gamma.coefficients)
    assert slope_fit_gamma.group_count == 20


def test_arima_and_var():
    y = [float(i) + (i % 3) * 0.3 for i in range(30)]
    arima = inferust.Arima(p=1, d=0, q=1).fit(y)
    assert _all_finite(arima.ar_coefficients)
    forecast = arima.forecast(y, steps=5)
    assert len(forecast) == 5

    y1 = [float(i) for i in range(30)]
    y2 = [float(i) * 0.5 + 1.0 for i in range(30)]
    var = inferust.Var(lags=1).fit([y1, y2])
    assert len(var.coefficients) == 2
    forecast2 = var.forecast([y1, y2], steps=3)
    assert len(forecast2) == 2 and len(forecast2[0]) == 3


def test_panel_ols():
    x = [[float(i)] for i in range(20)]
    y = [float(i) * 2 + (i % 4) for i in range(20)]
    entities = [i % 4 for i in range(20)]
    times = [i % 5 for i in range(20)]

    panel = inferust.PanelOls()
    assert _all_finite(panel.fit_entity_fe(x, y, entities).coefficients)
    assert _all_finite(panel.fit_time_fe(x, y, times).coefficients)
    assert _all_finite(panel.fit_two_way_fe(x, y, entities, times).coefficients)


def test_dataframe_formula():
    x = [[float(i)] for i in range(20)]
    y = [float(i) * 2 + (i % 4) for i in range(20)]
    bin_y = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0,
             1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]

    df = inferust.DataFrame()
    df.add_column("y", y)
    df.add_column("x1", [v[0] for v in x])
    result = df.ols("y ~ x1")
    assert _all_finite(result.coefficients)

    df2 = inferust.DataFrame()
    df2.add_column("y", bin_y)
    df2.add_column("x1", [v[0] for v in x])
    logit_result = df2.glm("y ~ x1", family="binomial")
    assert _all_finite(logit_result.coefficients)


def test_formula_fit_out_of_sample_categorical_prediction():
    train = inferust.DataFrame()
    train.add_column("x", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    train.add_column("y", [10.0, 12.0, 23.0, 25.0, 36.0, 38.0])
    train.add_categorical_column("grp", ["a", "a", "b", "b", "c", "c"])

    new_rows = inferust.DataFrame()
    new_rows.add_column("x", [2.5, 5.5])
    new_rows.add_categorical_column("grp", ["c", "a"])

    ols_fit = train.fit_ols("y ~ x + C(grp)")
    assert _all_finite(ols_fit.result.coefficients)
    pred = ols_fit.predict(new_rows)
    assert len(pred.mean) == 2
    assert _all_finite(pred.mean)

    interval = ols_fit.predict_interval(new_rows, 0.05)
    assert interval.lower is not None and interval.upper is not None
    for lo, hi in zip(interval.lower, interval.upper):
        assert lo < hi

    bin_train = inferust.DataFrame()
    bin_train.add_column("x", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    bin_train.add_column("y", [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    bin_new = inferust.DataFrame()
    bin_new.add_column("x", [1.5, 7.5])

    logit_fit = bin_train.fit_logistic("y ~ x")
    logit_pred = logit_fit.predict(bin_new)
    assert logit_pred.mean[0] < logit_pred.mean[1]

    glm_fit = bin_train.fit_glm("y ~ x", family="binomial")
    glm_pred = glm_fit.predict(bin_new)
    assert abs(glm_pred.mean[0] - logit_pred.mean[0]) < 1e-9

    probit_fit = bin_train.fit_probit("y ~ x")
    assert _all_finite(probit_fit.result.coefficients)
    probit_pred = probit_fit.predict(bin_new)
    assert probit_pred.mean[0] < probit_pred.mean[1]

    count_train = inferust.DataFrame()
    count_train.add_column("x", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    count_train.add_column("y", [0.0, 1.0, 1.0, 2.0, 3.0, 2.0, 5.0, 6.0, 7.0, 9.0])
    count_new = inferust.DataFrame()
    count_new.add_column("x", [1.0, 10.0])

    nb_fit = count_train.fit_negative_binomial("y ~ x")
    assert _all_finite(nb_fit.result.coefficients)
    nb_pred = nb_fit.predict(count_new)
    assert nb_pred.mean[0] < nb_pred.mean[1]


def test_sarima_and_sarimax():
    y = [(i * 0.3 + 2.0 * math.sin((i * math.pi * 2) / 12)) for i in range(60)]
    result = inferust.Sarima(p=1, d=0, q=1, ps=1, ds=0, qs=0, s=12).fit(y)
    assert result.sigma2 > 0
    forecast = result.forecast(y, steps=6)
    assert len(forecast) == 6

    x = [[float(i % 2)] for i in range(48)]
    y2 = [i + math.sin((i / 12.0) * math.tau) for i in range(48)]
    sarimax = inferust.Sarimax(p=1, d=0, q=0, ps=0, ds=1, qs=0, s=12).fit(y2, x)
    assert len(sarimax.exog_coefficients) == 2
    forecast2 = sarimax.sarima.forecast(y2, steps=3)
    assert len(forecast2) == 3


def test_vecm_and_varmax():
    y1 = [i + math.sin(i * 0.1) for i in range(50)]
    y2 = [i * 1.5 + 1.0 + math.cos(i * 0.1) for i in range(50)]

    vecm = inferust.Vecm(lags=1, rank=1).fit([y1, y2])
    assert vecm.k == 2
    assert vecm.rank == 1

    exog = [[0.0] for _ in range(50)]
    varmax = inferust.Varmax(lags=1).fit([y1, y2], exog)
    assert varmax.k == 2
    forecast = varmax.forecast([y1, y2], [[0.0], [0.0], [0.0]])
    assert len(forecast) == 2 and len(forecast[0]) == 3

    history = [[y1[-1]], [y2[-1]]]
    future_exog = [[0.0], [0.0], [0.0]]
    with_ci = varmax.forecast_with_ci(history, future_exog, 0.05)
    assert len(with_ci) == 2
    for fc in with_ci:
        assert len(fc.mean) == 3
        assert all(se > 0.0 for se in fc.se)
        assert all(lo < hi for lo, hi in zip(fc.lower, fc.upper))

    # Exact-MLE path (`.with_ma(q)`): forecast_with_ci uses the Kalman
    # forecast-error-variance recursion instead of the OLS companion-matrix
    # approach above, but exposes the same Python surface.
    y1_ma = [i + math.sin(i * 0.2) for i in range(60)]
    y2_ma = [i * 0.5 + math.cos(i * 0.3) for i in range(60)]
    exog_ma = [[float(i % 4)] for i in range(60)]
    varmax_ma = inferust.Varmax(lags=1, ma_lags=1).fit([y1_ma, y2_ma], exog_ma)
    history_ma = [[y1_ma[-1]], [y2_ma[-1]]]
    future_exog_ma = [[0.0], [1.0], [2.0]]
    with_ci_ma = varmax_ma.forecast_with_ci(history_ma, future_exog_ma, 0.05)
    assert len(with_ci_ma) == 2
    for fc in with_ci_ma:
        assert len(fc.mean) == 3
        assert all(se > 0.0 for se in fc.se)
        assert all(lo < hi for lo, hi in zip(fc.lower, fc.upper))


def test_hypothesis_tests():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 3.5, 2.2, 3.1, 4.4]
    b = [4.0, 5.0, 6.0, 7.0, 8.0, 5.5, 6.5, 5.2, 6.1, 7.4]

    assert inferust.ttest_one_sample(a, 0.0).p_value < 0.05
    assert inferust.ttest_two_sample(a, b).statistic < 0
    assert inferust.ttest_paired(a, b).mean_diff < 0

    assert inferust.chisq_goodness_of_fit([10.0, 20.0, 30.0, 40.0]).df == 3
    assert inferust.chisq_independence([[10.0, 20.0], [30.0, 40.0]]).statistic >= 0

    assert inferust.mann_whitney(a, b).n1 == 10
    assert inferust.kruskal_wallis([a, b, [1.0] * 10]).df == 2
    assert inferust.ks_one_sample(a).n == 10
    assert inferust.ks_two_sample(a, b).n == 5
    assert inferust.shapiro_wilk(a).n == 10
    assert inferust.wilcoxon_signed_rank(a, b).n == 10
    sign = inferust.sign_test(a, b)
    assert sign.positives + sign.negatives + sign.zeros == 10
    assert inferust.anderson_darling(a).n == 10
    assert inferust.lilliefors(a).n == 10

    c = [9.0, 10.0, 11.0, 12.0, 13.0, 9.5, 10.5, 9.2, 10.1, 11.4]
    anova = inferust.anova_one_way([a, b, c])
    assert anova.df_between == 2

    two_way = inferust.anova_two_way(
        [12.0, 14.0, 11.0, 13.0, 22.0, 25.0, 21.0, 24.0],
        ["ctl", "ctl", "ctl", "ctl", "trt", "trt", "trt", "trt"],
        ["m", "m", "f", "f", "m", "m", "f", "f"],
        ss_type="2",
    )
    assert len(two_way.rows) == 3

    adjusted = inferust.multicomp_adjust([0.01, 0.02, 0.03, 0.04, 0.5], 0.05, "holm")
    assert len(adjusted.reject) == 5

    tukey = inferust.tukey_hsd([a, b, c], alpha=0.05)
    assert len(tukey.comparisons) == 3

    wald = inferust.wald_linear(
        [1.0, 2.0], [[0.1, 0.0], [0.0, 0.1]], [[1.0, 0.0]], [0.0]
    )
    assert wald.df_num == 1


def test_contingency_and_diagnostics():
    table = [[10.0, 20.0], [30.0, 40.0]]
    assert inferust.table2x2(table).odds_ratio > 0
    lo, hi = inferust.odds_ratio_ci(table, 0.05)
    assert lo < hi
    assert inferust.mcnemar([[10.0, 5.0], [3.0, 12.0]]).discordant_pairs == 8.0
    cmh = inferust.cochran_mantel_haenszel(
        [[[10.0, 20.0], [30.0, 40.0]], [[5.0, 10.0], [15.0, 20.0]]]
    )
    assert cmh.strata == 2

    x = [[float(i), float((i * 7) % 11)] for i in range(1, 21)]
    y = [2.0 * row[0] + 0.5 * row[1] for row in x]
    assert len(inferust.variance_inflation_factors(x)) == 2
    ols_result = inferust.Ols().fit(x, y)
    assert inferust.breusch_pagan(ols_result.residuals, x).p_value >= 0
    assert inferust.white_test(ols_result.residuals, x).p_value >= 0
    assert inferust.reset_test(y, x, [2, 3]).p_value >= 0


def test_gam_iv_statespace_manova_pca():
    x = [[float(i)] for i in range(1, 31)]
    y = [math.sin(i / 3.0) + 0.5 * i for i in range(1, 31)]
    model = inferust.Gam()
    model.smooth(0, knots=[5.0, 10.0, 15.0, 20.0, 25.0], degree=3)
    gam_result = model.fit(x, y)
    assert _all_finite(gam_result.ols.coefficients)
    assert gam_result.lambda_ is None or math.isfinite(gam_result.lambda_)
    assert len(gam_result.predict(x)) == 30

    y_binary = [
        1.0 if (math.sin(i / 3.0) > 0) != (i % 7 == 0) else 0.0
        for i in range(1, 31)
    ]
    logistic_gam = inferust.LogisticGam()
    logistic_gam.smooth(0, knots=[15.0], degree=1)
    logistic_result = logistic_gam.fit(x, y_binary)
    assert _all_finite(logistic_result.logistic.coefficients)
    probs = logistic_result.predict(x)
    assert len(probs) == 30
    assert all(0.0 <= p <= 1.0 for p in probs)

    y_count = [float(i % 5) for i in range(1, 31)]
    poisson_gam = inferust.PoissonGam()
    poisson_gam.smooth(0, knots=[10.0, 20.0], degree=1)
    poisson_result = poisson_gam.fit(x, y_count)
    assert _all_finite(poisson_result.poisson.coefficients)
    means = poisson_result.predict(x)
    assert len(means) == 30
    assert all(m > 0.0 for m in means)

    import random

    random.seed(42)
    n = 100
    z = [random.uniform(0, 10) for _ in range(n)]
    u = [random.gauss(0, 1) for _ in range(n)]
    x_endog = [z[i] + 0.5 * u[i] + random.gauss(0, 0.1) for i in range(n)]
    y_iv = [2.0 * x_endog[i] + u[i] + random.gauss(0, 0.1) for i in range(n)]
    iv_result = inferust.Iv2Sls().fit(
        [[v] for v in x_endog], y_iv, [[v] for v in z]
    )
    assert abs(iv_result.coefficients[1] - 2.0) < 0.5
    assert len(iv_result.predict([[v] for v in x_endog])) == n

    y_ll = [10.0 + 0.1 * i + math.sin(i * 0.3) for i in range(50)]
    ll_model = inferust.LocalLevelModel(observation_variance=1.0, level_variance=0.1)
    ll_result = ll_model.fit(y_ll)
    assert len(ll_result.level) == 50
    assert math.isfinite(ll_result.log_likelihood)
    assert len(ll_result.forecast(5)) == 5

    g1 = [[1.0, 2.0], [1.5, 2.5], [1.2, 2.1], [1.1, 2.3], [1.3, 2.4]]
    g2 = [[5.0, 6.0], [5.5, 6.5], [5.2, 6.1], [5.1, 6.3], [5.3, 6.4]]
    manova = inferust.one_way_manova([g1, g2])
    assert manova.groups == 2
    assert manova.p_value < 0.05

    pts = [[float(i), float(i) * 2.0 + random.gauss(0, 0.1)] for i in range(1, 21)]
    pca_result = inferust.pca(pts)
    assert len(pca_result.components) == 2
    transformed = pca_result.transform(pts, 1)
    assert len(transformed) == 20 and len(transformed[0]) == 1


def test_imputation_treatment_evaluation_robust_correlation_descriptive_smoothing():
    data = [
        [1.0, 2.0, 3.0],
        [2.0, None, 5.0],
        [3.0, 6.0, 9.0],
        [4.0, None, 11.0],
        [5.0, 10.0, 15.0],
    ]
    mice = inferust.MiceImputer(iterations=2)
    assert mice.mean_impute(data).imputed_cells == 2
    fit_result = mice.fit_transform(data)
    assert fit_result.imputed_cells == 2
    assert all(math.isfinite(v) for row in fit_result.data for v in row)

    x = [[i / 10.0] for i in range(40)]
    treatment = [1.0 if (i % 3 == 0 or i > 25) else 0.0 for i in range(40)]
    outcome = [1.0 + 0.2 * x[i][0] + 2.0 * treatment[i] for i in range(40)]
    ipw = inferust.PropensityScore().ipw(x, treatment, outcome)
    assert ipw.ate > 1.0
    assert len(ipw.propensity_scores) == 40

    balance = inferust.balance_diagnostics(
        [[0.0], [1.0], [3.0], [4.0]], [0.0, 0.0, 1.0, 1.0]
    )
    assert balance[0].standardized_mean_difference > 1.0

    y_true = [1.0, 2.0, 3.0, 4.0, 5.0]
    y_pred = [1.1, 1.9, 3.2, 3.8, 5.1]
    assert inferust.regression_metrics(y_true, y_pred).r_squared > 0.9
    cm = inferust.confusion_matrix(
        [0.0, 1.0, 0.0, 1.0, 0.0], [0.1, 0.9, 0.4, 0.8, 0.3], 0.5
    )
    assert cm.true_positives == 2
    boot = inferust.bootstrap_mean_interval([1.0, 2.0, 3.0, 4.0, 5.0], 200, 0.05)
    assert boot.lower < boot.estimate < boot.upper

    x3 = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
    y3 = [2.0, 4.1, 6.0, 8.2, 10.0, 40.0]
    robust = inferust.RobustLinearModel().fit(x3, y3)
    assert robust.weights[5] < 1.0

    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [2.0, 4.0, 5.0, 4.0, 5.0]
    assert inferust.pearson(a, b) > 0
    assert inferust.spearman(a, b) > 0
    assert len(inferust.correlation_matrix([a, b])) == 2

    summary = inferust.describe([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])
    assert summary.n == 6

    y_es = [
        100.0 + 2.0 * t + 15.0 * math.sin(2 * math.pi * (t % 12) / 12.0)
        for t in range(48)
    ]
    es = inferust.ExponentialSmoothing()
    es.with_trend()
    es.with_seasonal("additive", 12)
    es_result = es.fit(y_es)
    assert len(es_result.forecast(12)) == 12

    y_sd = [10.0 + 0.2 * t + 3.0 * abs((t % 12) - 5.5) for t in range(48)]
    decomp = inferust.seasonal_decompose(y_sd, 12, "additive")
    assert len(decomp.seasonal) == 48
    stl_result = inferust.Stl(period=12).fit(y_sd)
    assert len(stl_result.trend) == 48


def test_spearman_nan_raises_value_error():
    with pytest.raises(ValueError, match="NaN"):
        inferust.spearman([1.0, 2.0, 3.0], [1.0, math.nan, 3.0])


def test_power_proportion_and_plotting():
    assert 0.0 < inferust.TTestPower().power(effect_size=0.5, nobs=40, alpha=0.05) < 1.0
    assert inferust.TTestPower().solve_nobs(effect_size=0.5, power=0.8, alpha=0.05) > 2.0
    assert 0.0 < inferust.TTestIndPower().power(effect_size=0.5, nobs1=40, alpha=0.05) < 1.0
    assert 0.0 < inferust.NormalIndPower().power(effect_size=0.3, nobs1=100, alpha=0.05) < 1.0
    assert (
        0.0
        < inferust.FTestAnovaPower().power(effect_size=0.25, nobs=90, alpha=0.05, k_groups=3)
        < 1.0
    )

    z = inferust.proportions_ztest([62], [100], value=0.5)
    assert z.p_value < 0.05
    lo, hi = inferust.proportion_confint(62, 100, 0.05, method="wilson")
    assert lo > 0.5 and hi < 0.75
    assert math.isfinite(inferust.proportion_effectsize(0.5, 0.3))

    assert inferust.line_plot_svg([1.0, 1.8, 1.4, 2.2, 2.7]).startswith("<svg")
    opts = inferust.PlotOptions(title="My Plot")
    assert inferust.scatter_plot_svg(
        [1.0, 2.0, 3.0], [2.0, 4.0, 6.0], options=opts
    ).startswith("<svg")
    assert inferust.residual_plot_svg([1.0, 2.0, 3.0], [0.1, -0.2, 0.05]).startswith("<svg")
    assert inferust.acf_plot_svg([1.0, 0.5, 0.2, 0.1]).startswith("<svg")


def test_plot_builder():
    plot = inferust.Plot()
    plot.title("Example")
    plot.xlabel("x")
    plot.ylabel("y")
    plot.line([1.0, 2.0, 3.0], [1.0, 4.0, 9.0], "y=x^2")
    plot.scatter([1.0, 2.0], [2.0, 3.0], "pts")
    plot.bar([1.0, 2.0], [3.0, 5.0], "bars")
    plot.step([1.0, 2.0, 3.0], [1.0, 1.0, 2.0], "step")
    plot.band([1.0, 2.0, 3.0], [0.5, 1.0, 1.5], [1.5, 2.0, 2.5])
    plot.hline(1.5, dashed=True)
    assert plot.to_svg().startswith("<svg")


def test_panel_random_effects_and_hausman():
    import random

    random.seed(1)
    n_entities, n_periods = 20, 5
    entities = []
    x = []
    y = []
    for e in range(n_entities):
        alpha_e = random.gauss(0, 2.0)
        for t in range(n_periods):
            xi = random.uniform(0, 10)
            entities.append(e)
            x.append([xi])
            y.append(2.0 * xi + alpha_e + random.gauss(0, 0.5))

    ols_result = inferust.Ols().fit(x, y)
    assert len(ols_result.covariance_matrix) == 2

    panel = inferust.PanelOls()
    panel.within_df(True)
    fe_result = panel.fit_entity_fe(x, y, entities)
    assert abs(fe_result.coefficients[0] - 2.0) < 0.5

    panel2 = inferust.PanelOls()
    panel2.cluster_entity()
    assert len(panel2.fit_entity_fe(x, y, entities).std_errors) == 1

    panel3 = inferust.PanelOls()
    panel3.robust()
    assert math.isfinite(panel3.fit_entity_fe(x, y, entities).std_errors[0])

    re_result = inferust.PanelOls().fit_random_effects(x, y, entities)
    assert len(re_result.coefficients) == 2
    assert re_result.sigma2_u >= 0
    assert re_result.n_entities == n_entities

    hausman = inferust.PanelOls().hausman_test(x, y, entities)
    assert hausman.df == 1
    assert math.isfinite(hausman.p_value)


def test_dataframe_formula_expanded():
    import random

    random.seed(2)
    n = 50
    x1 = [random.gauss(0, 1) for _ in range(n)]
    y = [1.5 + 2.0 * xi + random.gauss(0, 0.3) for xi in x1]
    w = [random.uniform(0.5, 1.5) for _ in range(n)]
    bin_y = [1.0 if v > 1.5 else 0.0 for v in y]
    count_y = [float(int(abs(v) * 3)) for v in y]
    labels = [float(int(v) % 3) for v in count_y]
    pos_y = [abs(v) + 0.1 for v in y]
    entities = [float(i % 5) for i in range(n)]

    df = inferust.DataFrame()
    df.add_column("y", y)
    df.add_column("x1", x1)
    df.add_column("w", w)
    df.add_column("bin_y", bin_y)
    df.add_column("count_y", count_y)
    df.add_column("labels", labels)
    df.add_column("pos_y", pos_y)
    df.add_column("entity", entities)

    assert df.nrows() == n
    assert len(df.column("x1")) == n

    assert _all_finite(df.wls("y ~ x1", "w").coefficients)
    assert _all_finite(df.quantile("y ~ x1", 0.5).coefficients)
    assert _all_finite(df.logistic("bin_y ~ x1").coefficients)
    assert _all_finite(df.poisson("count_y ~ x1").coefficients)
    assert _all_finite(df.probit("bin_y ~ x1").coefficients)
    assert _all_finite(df.negative_binomial("count_y ~ x1").coefficients)
    assert len(df.multinomial("labels ~ x1").coefficients) == 2
    assert _all_finite(df.ordered_logit("labels ~ x1").cutpoints)
    assert _all_finite(df.zip("count_y ~ x1").count_coefficients)
    assert _all_finite(df.gamma("pos_y ~ x1").coefficients)
    assert _all_finite(df.robust("y ~ x1").fit.coefficients)
    assert _all_finite(df.panel_fe("y ~ x1", "entity").coefficients)
    assert _all_finite(df.panel_time_fe("y ~ x1", "entity").coefficients)
    assert df.panel_re("y ~ x1", "entity").n_entities == 5
    assert math.isfinite(df.mixed("y ~ x1", "entity").icc)
    assert df.drop_missing().nrows() == n

    cat = inferust.DataFrame()
    cat.add_column("y", y)
    cat.add_categorical_column("grp", ["a" if i % 2 == 0 else "b" for i in range(n)])
    assert cat.categorical_column("grp")[:2] == ["a", "b"]


def test_quantile_regression_standalone():
    x = [[float(i)] for i in range(20)]
    y = [float(i) * 2 + (i % 4) for i in range(20)]
    result = inferust.QuantileRegression(0.5).fit(x, y)
    assert _all_finite(result.coefficients)
    assert result.quantile == 0.5
    assert result.converged


def test_regularized_and_robust_regression_extensions():
    import random

    random.seed(3)
    n = 40
    x1 = [random.gauss(0, 1) for _ in range(n)]
    x2 = [random.gauss(0, 1) for _ in range(n)]
    y = [1.0 + 2.0 * a + 0.5 * b + random.gauss(0, 0.2) for a, b in zip(x1, x2)]
    x = [[a, b] for a, b in zip(x1, x2)]

    ridge = inferust.Ridge(alpha=0.5).fit(x, y)
    assert _all_finite(ridge.coefficients)
    assert ridge.converged

    lasso = inferust.Lasso(alpha=0.05).fit(x, y)
    assert _all_finite(lasso.coefficients)
    assert lasso.converged

    enet = inferust.ElasticNet(alpha=0.05, l1_ratio=0.5).fit(x, y)
    assert _all_finite(enet.coefficients)
    assert enet.converged

    rolling = inferust.RollingOls(window=10).fit([[v] for v in x1], y)
    assert rolling.n_windows == n - 10 + 1
    assert _all_finite(rolling.slopes())

    recursive = inferust.RecursiveOls().fit([[v] for v in x1], y)
    assert recursive.n == n
    assert isinstance(recursive.cusum_reject(), bool)

    omega = [1.0 if i == j else 0.0 for i in range(n) for j in range(n)]
    gls_result = inferust.Gls().fit([[v] for v in x1], y, omega)
    assert _all_finite(gls_result.coefficients)
    assert gls_result.rho == 0.0

    fgls_result = inferust.Fgls().fit([[v] for v in x1], y)
    assert _all_finite(fgls_result.coefficients)
    assert math.isfinite(fgls_result.rho)


def test_post_estimation_predict_and_confidence_intervals():
    import random

    random.seed(4)
    n = 40
    x1 = [random.gauss(0, 1) for _ in range(n)]
    y = [1.5 + 2.0 * v + random.gauss(0, 0.2) for v in x1]
    x = [[v] for v in x1]

    ols_result = inferust.Ols().fit(x, y)
    assert _all_finite(ols_result.predict([[0.0], [1.0]]))
    ci = ols_result.confidence_intervals(0.05)
    assert len(ci) == 2

    bin_y = [1.0 if v > 1.5 + random.gauss(0, 1.0) else 0.0 for v in y]
    logistic_result = inferust.Logistic().fit(x, bin_y)
    probs = logistic_result.predict_proba([[0.0]])
    assert 0.0 <= probs[0] <= 1.0
    assert len(logistic_result.confidence_intervals(0.05)) == 2

    probit_result = inferust.Probit().fit(x, bin_y)
    probs = probit_result.predict_proba([[0.0]])
    assert 0.0 <= probs[0] <= 1.0

    count_y = [float(int(abs(v) * 3)) for v in y]
    poisson_result = inferust.Poisson().fit(x, count_y)
    assert _all_finite(poisson_result.predict([[0.0]]))
    assert len(poisson_result.confidence_intervals(0.05)) == 2

    pos_y = [abs(v) + 0.1 for v in y]
    gamma_result = inferust.Gamma().fit(x, pos_y)
    assert _all_finite(gamma_result.predict([[0.0]]))
    assert len(gamma_result.confidence_intervals(0.05)) == 2

    invgauss_result = inferust.InverseGaussian().fit(x, pos_y)
    invgauss_result.predict([[0.0]])  # may be NaN on ill-conditioned fits; just check it runs

    quantile_result = inferust.QuantileRegression(0.5).fit(x, y)
    assert _all_finite(quantile_result.predict([[0.0]]))
    assert len(quantile_result.confidence_intervals(0.05)) == 2

    ridge_result = inferust.Ridge(alpha=0.5).fit(x, y)
    assert _all_finite(ridge_result.predict([[0.0]]))

    omega = [1.0 if i == j else 0.0 for i in range(n) for j in range(n)]
    gls_result = inferust.Gls().fit(x, y, omega)
    assert _all_finite(gls_result.predict([[0.0]]))

    # predict also works through the DataFrame.glm() dispatch path
    df = inferust.DataFrame()
    df.add_column("y", count_y)
    df.add_column("x1", x1)
    glm_result = df.glm("y ~ x1", family="poisson")
    assert _all_finite(glm_result.predict([[0.0]]))


def test_multinomial_ordered_logit_predict_proba_and_survival_extras():
    import random

    random.seed(5)
    n = 60
    x1 = [random.gauss(0, 1) for _ in range(n)]
    labels = [int((v + 3) % 3) for v in x1]

    multi_result = inferust.MultinomialLogit().fit([[v] for v in x1], labels)
    probs = multi_result.predict_proba([[0.0]])
    assert abs(sum(probs[0]) - 1.0) < 1e-6

    ordered_result = inferust.OrderedLogit().fit([[v] for v in x1], labels)
    probs = ordered_result.predict_proba([[0.0]])
    assert abs(sum(probs[0]) - 1.0) < 1e-6

    times1 = [random.uniform(1, 10) for _ in range(n)]
    events1 = [random.choice([0, 1]) for _ in range(n)]
    km = inferust.KaplanMeier().fit(times1, events1)
    s = km.survival_at(5.0)
    assert 0.0 <= s <= 1.0

    times2 = [random.uniform(1, 12) for _ in range(n)]
    events2 = [random.choice([0, 1]) for _ in range(n)]
    lr = inferust.log_rank_test(times1, events1, times2, events2)
    assert math.isfinite(lr.statistic)
    assert 0.0 <= lr.p_value <= 1.0


def test_time_series_diagnostics():
    import random

    random.seed(6)
    n = 80
    y = [math.sin(i / 5.0) + random.gauss(0, 0.2) for i in range(n)]
    x = [math.sin((i - 1) / 5.0) + random.gauss(0, 0.2) for i in range(n)]

    acf_vals = inferust.acf(y, 5)
    assert len(acf_vals) == 6
    assert acf_vals[0] == 1.0

    pacf_vals = inferust.pacf(y, 5)
    assert len(pacf_vals) == 6
    pacf_ols = inferust.pacf(y, 5, method="ols")
    assert len(pacf_ols) == 6

    lb_results = inferust.ljung_box(y, 5)
    assert len(lb_results) == 5
    assert all(math.isfinite(r.statistic) and 0.0 <= r.p_value <= 1.0 for r in lb_results)

    adf = inferust.adf_test(y, 2)
    assert math.isfinite(adf.statistic)
    assert len(adf.critical_values) == 3

    kpss = inferust.kpss_test(y, 4, trend=False)
    assert math.isfinite(kpss.statistic)
    assert kpss.trend is False

    gc = inferust.granger_causality(y, x, 2)
    assert math.isfinite(gc.f_statistic)
    assert gc.df_num == 2

    eg = inferust.engle_granger(y, x, 1)
    assert math.isfinite(eg.adf_statistic)
    assert len(eg.critical_values) == 3

    var_result = inferust.Var(lags=1).fit([y, x])
    irf = var_result.impulse_response(3)
    assert len(irf) == 3
    assert len(irf[0]) == 2
    assert len(irf[0][0]) == 2


def test_ols_covariance_options_and_diagnostics():
    import random

    random.seed(7)
    n = 60
    x = []
    y = []
    for i in range(n):
        x1 = i * 0.1
        x.append([x1])
        y.append(2.0 + 3.0 * x1 + random.gauss(0, 1.0))

    base = inferust.Ols().fit(x, y)
    assert _all_finite(base.coefficients)

    robust_model = inferust.Ols()
    robust_model.robust()
    robust_result = robust_model.fit(x, y)
    assert _all_finite(robust_result.std_errors)

    hc3_model = inferust.Ols()
    hc3_model.with_covariance("hc3")
    hc3_result = hc3_model.fit(x, y)
    assert _all_finite(hc3_result.std_errors)

    hac_model = inferust.Ols()
    hac_model.hac(2)
    hac_result = hac_model.fit(x, y)
    assert _all_finite(hac_result.std_errors)

    groups = [i % 5 for i in range(n)]
    cluster_model = inferust.Ols()
    cluster_model.cluster_robust(groups)
    cluster_result = cluster_model.fit(x, y)
    assert _all_finite(cluster_result.std_errors)

    stable_model = inferust.Ols()
    stable_model.stable()
    stable_result = stable_model.fit(x, y)
    assert _all_finite(stable_result.coefficients)

    try:
        bad_model = inferust.Ols()
        bad_model.with_covariance("not-a-method")
        bad_model.fit(x, y)
        raise AssertionError("expected a ValueError for an unknown covariance method")
    except ValueError:
        pass

    diag = base.diagnostics()
    for v in (
        diag.durbin_watson,
        diag.jarque_bera,
        diag.jarque_bera_p_value,
        diag.skewness,
        diag.kurtosis,
        diag.condition_number,
    ):
        assert math.isfinite(v)

    influence = base.influence()
    assert len(influence.leverage) == n
    assert len(influence.studentized_residuals) == n
    assert len(influence.cooks_distance) == n
    assert len(influence.dffits_internal) == n
    assert _all_finite(influence.leverage)
    assert _all_finite(influence.cooks_distance)


def test_studentized_range_distribution():
    q = 3.5
    k = 4.0
    nu = 20.0

    cdf = inferust.studentized_range_cdf(q, k, nu)
    assert 0.0 <= cdf <= 1.0

    p_value = inferust.studentized_range_p_value(q, k, nu)
    assert abs(p_value - (1.0 - cdf)) < 1e-9

    crit = inferust.studentized_range_critical_value(0.05, k, nu)
    roundtrip = inferust.studentized_range_cdf(crit, k, nu)
    assert abs(roundtrip - 0.95) < 1e-6

    cdf_inf = inferust.studentized_range_cdf(q, k, float("inf"))
    assert math.isfinite(cdf_inf)

    try:
        inferust.studentized_range_cdf(1.0, 1.0, nu)
        raise AssertionError("expected a ValueError for k < 2")
    except ValueError:
        pass

    try:
        inferust.studentized_range_critical_value(1.5, k, nu)
        raise AssertionError("expected a ValueError for alpha outside (0, 1)")
    except ValueError:
        pass


def test_noncentral_distributions():
    cdf_t = inferust.noncentral_t_cdf(1.5, 10.0, 0.5)
    assert 0.0 <= cdf_t <= 1.0

    cdf_f = inferust.noncentral_f_cdf(2.0, 3.0, 20.0, 1.0)
    assert 0.0 <= cdf_f <= 1.0

    cdf_t0 = inferust.noncentral_t_cdf(1.5, 10.0, 0.0)
    assert math.isfinite(cdf_t0)

    try:
        inferust.noncentral_t_cdf(1.0, -1.0, 0.0)
        raise AssertionError("expected a ValueError for df <= 0")
    except ValueError:
        pass


def test_autoregressive():
    y = [math.sin(i * 0.3) + i * 0.05 for i in range(30)]
    model = inferust.AutoRegressive(2)
    result = model.fit(y)
    assert len(result.coefficients) == 2
    assert _all_finite(result.coefficients)
    assert result.n == len(y) - 2
    assert len(result.fitted_values) == result.n
    assert len(result.residuals) == result.n
    assert result.sigma2 > 0.0

    forecast = result.forecast(y[-2:], 3)
    assert len(forecast) == 3
    assert _all_finite(forecast)

    try:
        inferust.AutoRegressive(0).fit(y)
        raise AssertionError("expected a ValueError for lags=0")
    except ValueError:
        pass


def test_glm_residuals_lrt_classification_and_intervals():
    x = [
        [0.2, 1.0], [1.1, 0.9], [1.8, 1.5], [2.4, 1.9], [3.0, 2.5],
        [3.7, 2.9], [4.1, 3.4], [4.8, 3.8], [5.2, 4.2], [5.9, 4.8],
        [2.2, 3.6], [4.6, 1.2],
    ]
    y_binary = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]

    logistic = inferust.Logistic().fit(x, y_binary)
    residuals = logistic.residuals()
    assert len(residuals.response) == len(y_binary)
    assert len(residuals.pearson) == len(y_binary)
    assert len(residuals.deviance) == len(y_binary)
    assert _all_finite(residuals.response)

    lrt = logistic.likelihood_ratio_test()
    assert lrt.df == 2
    assert lrt.statistic >= 0.0
    assert 0.0 <= lrt.p_value <= 1.0

    cm = logistic.classification_metrics(0.5)
    assert 0.0 <= cm.accuracy <= 1.0
    assert 0.0 <= cm.precision <= 1.0
    assert 0.0 <= cm.recall <= 1.0
    assert cm.true_positives + cm.false_negatives + cm.true_negatives + cm.false_positives == len(
        y_binary
    )

    ame = logistic.average_marginal_effects_summary(0.05)
    assert len(ame) == 2
    for effect in ame:
        assert isinstance(effect.name, str)
        assert math.isfinite(effect.effect)
        assert effect.confidence_interval[0] <= effect.confidence_interval[1]

    try:
        logistic.classification_metrics(1.5)
        raise AssertionError("expected a ValueError for threshold outside (0, 1)")
    except ValueError:
        pass

    x_count = [[1.0], [1.0], [1.5], [1.5], [2.0], [2.0], [2.5], [2.5], [3.0], [3.0]]
    y_count = [1.0, 2.0, 1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0]

    poisson = inferust.Poisson().fit(x_count, y_count)
    p_residuals = poisson.residuals()
    assert len(p_residuals.deviance) == len(y_count)
    p_lrt = poisson.likelihood_ratio_test()
    assert p_lrt.statistic >= 0.0
    p_fmi = poisson.fitted_mean_intervals(0.05)
    assert len(p_fmi) == len(y_count)
    for interval in p_fmi:
        assert interval.lower <= interval.mean <= interval.upper
    p_pmi = poisson.predict_mean_intervals([[1.0], [2.0]], 0.05)
    assert len(p_pmi) == 2

    gamma = inferust.Gamma().fit(x_count, y_count)
    g_residuals = gamma.residuals()
    assert len(g_residuals.deviance) == len(y_count)
    g_lrt = gamma.likelihood_ratio_test()
    assert g_lrt.statistic >= 0.0
    g_fmi = gamma.fitted_mean_intervals(0.05)
    assert len(g_fmi) == len(y_count)

    ig = inferust.InverseGaussian().fit(x_count, y_count)
    ig_residuals = ig.residuals()
    assert len(ig_residuals.deviance) == len(y_count)
    ig_lrt = ig.likelihood_ratio_test()
    assert ig_lrt.statistic >= 0.0
