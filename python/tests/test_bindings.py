"""Smoke tests for the inferust Python bindings.

Each test fits a model on small synthetic data and checks the result has
sane shape and finite values. These are not statistical correctness tests
(the Rust crate's own `cargo test` suite covers that) - they exist to catch
binding regressions: wrong argument order, missing fields, panics crossing
the FFI boundary, etc.
"""

import math

import inferust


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


def test_survival():
    times = [5.0, 8.0, 12.0, 3.0, 15.0, 20.0, 7.0, 10.0, 25.0, 18.0]
    events = [1, 1, 0, 1, 1, 0, 1, 1, 0, 1]
    km = inferust.KaplanMeier().fit(times, events)
    assert km.curve
    assert 0.0 <= km.curve[-1].survival <= 1.0

    x = [[float(i)] for i in range(1, 11)]
    cox = inferust.CoxPh().fit(times, events, x)
    assert _all_finite(cox.coefficients)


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
