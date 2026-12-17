"""Type stubs for the inferust PyO3 bindings."""

from typing import Callable, Optional

class OlsResult:
    coefficients: list[float]
    std_errors: list[float]
    t_statistics: list[float]
    p_values: list[float]
    r_squared: float
    adj_r_squared: float
    f_statistic: float
    f_p_value: float
    aic: float
    bic: float
    ssr: float
    condition_number: float
    fitted_values: list[float]
    residuals: list[float]
    feature_names: list[str]
    covariance_matrix: list[list[float]]
    def summary(self) -> str: ...
    def predict(self, x: list[list[float]]) -> list[float]: ...
    def confidence_intervals(self, alpha: float) -> list[tuple[float, float]]: ...
    def influence(self) -> OlsInfluence: ...
    def diagnostics(self) -> OlsDiagnostics: ...

class OlsDiagnostics:
    durbin_watson: float
    jarque_bera: float
    jarque_bera_p_value: float
    skewness: float
    kurtosis: float
    condition_number: float

class OlsInfluence:
    leverage: list[float]
    studentized_residuals: list[float]
    cooks_distance: list[float]
    dffits_internal: list[float]

class Ols:
    def __init__(
        self, add_intercept: bool = True, feature_names: Optional[list[str]] = None
    ) -> None: ...
    def stable(self) -> None: ...
    def robust(self) -> None: ...
    def with_covariance(self, method: str) -> None: ...
    def hac(self, lags: int) -> None: ...
    def cluster_robust(self, groups: list[int]) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> OlsResult: ...

class Wls:
    def __init__(
        self, add_intercept: bool = True, feature_names: Optional[list[str]] = None
    ) -> None: ...
    def fit(
        self, x: list[list[float]], y: list[float], weights: list[float]
    ) -> OlsResult: ...

class RegularizedResult:
    coefficients: list[float]
    feature_names: list[str]
    fitted_values: list[float]
    residuals: list[float]
    r_squared: float
    n: int
    k: int
    alpha: float
    l1_ratio: float
    n_iter: int
    converged: bool
    def predict(self, x: list[list[float]]) -> list[float]: ...

class Ridge:
    def __init__(
        self,
        alpha: float = 1.0,
        add_intercept: bool = True,
        feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> RegularizedResult: ...

class Lasso:
    def __init__(
        self,
        alpha: float = 1.0,
        add_intercept: bool = True,
        max_iter: int = 5000,
        tolerance: float = 1e-10,
        feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> RegularizedResult: ...

class ElasticNet:
    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        add_intercept: bool = True,
        max_iter: int = 5000,
        tolerance: float = 1e-10,
        feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> RegularizedResult: ...

class RollingOlsResult:
    coefficients: list[list[float]]
    std_errors: list[list[float]]
    r_squared: list[float]
    mse_resid: list[float]
    window: int
    n_windows: int
    feature_names: list[str]
    def slopes(self) -> list[float]: ...

class RollingOls:
    def __init__(
        self,
        window: int,
        add_intercept: bool = True,
        feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> RollingOlsResult: ...

class RecursiveOlsResult:
    coefficients: list[list[float]]
    recursive_residuals: list[float]
    cusum: list[float]
    cusum_boundary: list[float]
    sigma: float
    init_obs: int
    n: int
    feature_names: list[str]
    def cusum_reject(self) -> bool: ...

class RecursiveOls:
    def __init__(
        self,
        add_intercept: bool = True,
        init_obs: Optional[int] = None,
        feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> RecursiveOlsResult: ...

class GlsResult:
    coefficients: list[float]
    std_errors: list[float]
    t_statistics: list[float]
    p_values: list[float]
    r_squared: float
    adj_r_squared: float
    mse_resid: float
    fitted_values: list[float]
    residuals: list[float]
    n: int
    k: int
    df_resid: int
    feature_names: list[str]
    rho: float
    def predict(self, x: list[list[float]]) -> list[float]: ...

class Gls:
    def __init__(
        self, add_intercept: bool = True, feature_names: Optional[list[str]] = None
    ) -> None: ...
    def fit(
        self, x: list[list[float]], y: list[float], omega: list[float]
    ) -> GlsResult: ...

class Fgls:
    def __init__(
        self,
        add_intercept: bool = True,
        max_iter: int = 50,
        tolerance: float = 1e-8,
        feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> GlsResult: ...

class GlmResiduals:
    response: list[float]
    pearson: list[float]
    deviance: list[float]

class LikelihoodRatioTest:
    statistic: float
    df: int
    p_value: float

class BinaryClassificationMetrics:
    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    log_loss: float
    brier_score: float

class GlmPredictionInterval:
    mean: float
    lower: float
    upper: float

class LogisticMarginalEffect:
    name: str
    effect: float
    std_error: float
    z_statistic: float
    p_value: float
    confidence_interval: tuple[float, float]

class LogisticResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_probabilities: list[float]
    log_likelihood: float
    pseudo_r_squared: float
    aic: float
    bic: float
    feature_names: list[str]
    def predict_proba(self, x: list[list[float]]) -> list[float]: ...
    def confidence_intervals(self, alpha: float) -> list[tuple[float, float]]: ...
    def residuals(self) -> GlmResiduals: ...
    def likelihood_ratio_test(self) -> LikelihoodRatioTest: ...
    def classification_metrics(self, threshold: float) -> BinaryClassificationMetrics: ...
    def average_marginal_effects_summary(self, alpha: float) -> list[LogisticMarginalEffect]: ...

class Logistic:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> LogisticResult: ...

class ProbitResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_probabilities: list[float]
    log_likelihood: float
    pseudo_r_squared: float
    aic: float
    bic: float
    feature_names: list[str]
    def predict_proba(self, x: list[list[float]]) -> list[float]: ...

class Probit:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> ProbitResult: ...

class PoissonResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_values: list[float]
    log_likelihood: float
    pseudo_r_squared: float
    deviance: float
    aic: float
    bic: float
    feature_names: list[str]
    def predict(self, x: list[list[float]]) -> list[float]: ...
    def confidence_intervals(self, alpha: float) -> list[tuple[float, float]]: ...
    def residuals(self) -> GlmResiduals: ...
    def likelihood_ratio_test(self) -> LikelihoodRatioTest: ...
    def fitted_mean_intervals(self, alpha: float) -> list[GlmPredictionInterval]: ...
    def predict_mean_intervals(
        self, x: list[list[float]], alpha: float
    ) -> list[GlmPredictionInterval]: ...

class Poisson:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> PoissonResult: ...

class GammaResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_values: list[float]
    log_likelihood: float
    pseudo_r_squared: float
    deviance: float
    dispersion: float
    aic: float
    bic: float
    feature_names: list[str]
    def predict(self, x: list[list[float]]) -> list[float]: ...
    def confidence_intervals(self, alpha: float) -> list[tuple[float, float]]: ...
    def residuals(self) -> GlmResiduals: ...
    def likelihood_ratio_test(self) -> LikelihoodRatioTest: ...
    def fitted_mean_intervals(self, alpha: float) -> list[GlmPredictionInterval]: ...
    def predict_mean_intervals(
        self, x: list[list[float]], alpha: float
    ) -> list[GlmPredictionInterval]: ...

class Gamma:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> GammaResult: ...

class TweedieResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_values: list[float]
    log_likelihood: float
    pseudo_r_squared: float
    deviance: float
    dispersion: float
    aic: float
    bic: float
    var_power: float
    feature_names: list[str]
    def residuals(self) -> GlmResiduals: ...
    def likelihood_ratio_test(self) -> LikelihoodRatioTest: ...
    def fitted_mean_intervals(self, alpha: float) -> list[GlmPredictionInterval]: ...
    def predict_mean_intervals(
        self, x: list[list[float]], alpha: float
    ) -> list[GlmPredictionInterval]: ...

class Tweedie:
    def __init__(
        self, var_power: float = 1.5, feature_names: Optional[list[str]] = None
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> TweedieResult: ...

class InverseGaussianResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_values: list[float]
    log_likelihood: float
    pseudo_r_squared: float
    deviance: float
    dispersion: float
    aic: float
    bic: float
    feature_names: list[str]
    def predict(self, x: list[list[float]]) -> list[float]: ...
    def residuals(self) -> GlmResiduals: ...
    def likelihood_ratio_test(self) -> LikelihoodRatioTest: ...

class InverseGaussian:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> InverseGaussianResult: ...

class NegativeBinomialResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_values: list[float]
    alpha: float
    log_likelihood: float
    aic: float
    bic: float
    feature_names: list[str]

class NegativeBinomial:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> NegativeBinomialResult: ...

class MultinomialLogitResult:
    coefficients: list[list[float]]
    std_errors: list[list[float]]
    z_statistics: list[list[float]]
    p_values: list[list[float]]
    log_likelihood: float
    aic: float
    bic: float
    feature_names: list[str]
    def predict_proba(self, x: list[list[float]]) -> list[list[float]]: ...

class MultinomialLogit:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[int]) -> MultinomialLogitResult: ...

class OrderedLogitResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    cutpoints: list[float]
    cutpoint_std_errors: list[float]
    log_likelihood: float
    aic: float
    bic: float
    feature_names: list[str]
    def predict_proba(self, x: list[list[float]]) -> list[list[float]]: ...

class OrderedLogit:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[int]) -> OrderedLogitResult: ...

class ZeroInflatedPoissonResult:
    count_coefficients: list[float]
    count_std_errors: list[float]
    inflation_coefficients: list[float]
    inflation_std_errors: list[float]
    fitted_means: list[float]
    zero_probabilities: list[float]
    log_likelihood: float
    aic: float
    bic: float

class ZeroInflatedPoisson:
    def __init__(
        self,
        feature_names: Optional[list[str]] = None,
        inflation_feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(
        self, x: list[list[float]], y: list[float], inflation_x: list[list[float]]
    ) -> ZeroInflatedPoissonResult: ...

class ZeroInflatedNegativeBinomialResult:
    count_coefficients: list[float]
    count_std_errors: list[float]
    inflation_coefficients: list[float]
    inflation_std_errors: list[float]
    alpha: float
    fitted_means: list[float]
    zero_probabilities: list[float]
    log_likelihood: float
    aic: float
    bic: float

class ZeroInflatedNegativeBinomial:
    def __init__(
        self,
        feature_names: Optional[list[str]] = None,
        inflation_feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(
        self, x: list[list[float]], y: list[float], inflation_x: list[list[float]]
    ) -> ZeroInflatedNegativeBinomialResult: ...

class KmStep:
    time: float
    n_at_risk: int
    n_events: int
    survival: float
    ci_lower: float
    ci_upper: float

class KaplanMeierResult:
    curve: list[KmStep]
    n: int
    n_events: int
    rmst: float
    median_survival: Optional[float]
    def survival_at(self, t: float) -> float: ...

class KaplanMeier:
    def __init__(self) -> None: ...
    def fit(self, times: list[float], events: list[int]) -> KaplanMeierResult: ...

class LogRankResult:
    statistic: float
    p_value: float

def log_rank_test(
    times1: list[float],
    events1: list[int],
    times2: list[float],
    events2: list[int],
) -> LogRankResult: ...

class CoxPhResult:
    coefficients: list[float]
    hazard_ratios: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    hr_ci: list[tuple[float, float]]
    log_likelihood: float
    lr_statistic: float
    lr_p_value: float
    feature_names: list[str]
    n: int
    n_events: int

class CoxPh:
    def __init__(
        self,
        feature_names: Optional[list[str]] = None,
        ties: Optional[str] = None,
    ) -> None: ...
    def fit(
        self, times: list[float], events: list[int], x: list[list[float]]
    ) -> CoxPhResult: ...

class MixedLinearResult:
    coefficients: list[float]
    std_errors: list[float]
    t_statistics: list[float]
    p_values: list[float]
    feature_names: list[str]
    random_intercepts: dict[int, float]
    fitted_values: list[float]
    residuals: list[float]
    var_random: float
    var_residual: float
    icc: float
    group_count: int
    reml_loglik: float

class MixedLinear:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit_random_intercept(
        self, x: list[list[float]], y: list[float], groups: list[int]
    ) -> MixedLinearResult: ...

class GlmmResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    feature_names: list[str]
    random_intercepts: dict[int, float]
    fitted_values: list[float]
    variance_random: float
    group_count: int
    iterations: int
    dispersion: float

class GlmmSlopeResult:
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    feature_names: list[str]
    random_intercepts: dict[int, float]
    random_slopes: dict[int, float]
    fitted_values: list[float]
    variance_random: float
    variance_slope: float
    group_count: int
    iterations: int
    dispersion: float

class GlmmBinomial:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit_random_intercept(
        self, x: list[list[float]], y: list[float], groups: list[int]
    ) -> GlmmResult: ...
    def fit_random_intercept_slope(
        self, x: list[list[float]], y: list[float], groups: list[int], slope_col: int
    ) -> GlmmSlopeResult: ...

class GlmmPoisson:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit_random_intercept(
        self, x: list[list[float]], y: list[float], groups: list[int]
    ) -> GlmmResult: ...
    def fit_random_intercept_slope(
        self, x: list[list[float]], y: list[float], groups: list[int], slope_col: int
    ) -> GlmmSlopeResult: ...

class GlmmGamma:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit_random_intercept(
        self, x: list[list[float]], y: list[float], groups: list[int]
    ) -> GlmmResult: ...
    def fit_random_intercept_slope(
        self, x: list[list[float]], y: list[float], groups: list[int], slope_col: int
    ) -> GlmmSlopeResult: ...

class GlmmNegativeBinomial:
    def __init__(
        self, feature_names: Optional[list[str]] = None, alpha: Optional[float] = None
    ) -> None: ...
    def fit_random_intercept(
        self, x: list[list[float]], y: list[float], groups: list[int]
    ) -> GlmmResult: ...
    def fit_random_intercept_slope(
        self, x: list[list[float]], y: list[float], groups: list[int], slope_col: int
    ) -> GlmmSlopeResult: ...

class GeeResult:
    coefficients: list[float]
    robust_std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    feature_names: list[str]
    rho: float
    cluster_count: int

class Gee:
    def __init__(
        self,
        family: str,
        working_correlation: str = "independence",
        feature_names: Optional[list[str]] = None,
    ) -> None: ...
    def fit(
        self, x: list[list[float]], y: list[float], clusters: list[int]
    ) -> GeeResult: ...

class AutoRegressiveResult:
    intercept: float
    coefficients: list[float]
    fitted_values: list[float]
    residuals: list[float]
    sigma2: float
    n: int
    def forecast(self, history: list[float], steps: int) -> list[float]: ...

class AutoRegressive:
    def __init__(self, lags: int) -> None: ...
    def fit(self, y: list[float]) -> AutoRegressiveResult: ...

class ArimaResult:
    intercept: float
    ar_coefficients: list[float]
    ma_coefficients: list[float]
    fitted_values: list[float]
    residuals: list[float]
    sigma2: float
    log_likelihood: float
    aic: float
    bic: float
    n: int
    p: int
    d: int
    q: int
    def forecast(self, history: list[float], steps: int) -> list[float]: ...
    def forecast_with_ci(
        self, history: list[float], steps: int, alpha: float
    ) -> ForecastResult: ...

class Arima:
    def __init__(self, p: int, d: int, q: int, exact_mle: bool = False) -> None: ...
    def fit(self, y: list[float]) -> ArimaResult: ...

class ForecastResult:
    mean: list[float]
    se: list[float]
    lower: list[float]
    upper: list[float]
    alpha: float

class VarResult:
    coefficients: list[list[float]]
    residuals: list[list[float]]
    n: int
    k: int
    lags: int
    aic: float
    bic: float
    def forecast(
        self, history: list[list[float]], steps: int
    ) -> list[list[float]]: ...
    def impulse_response(self, periods: int) -> list[list[list[float]]]: ...
    def forecast_with_ci(
        self, history: list[list[float]], steps: int, alpha: float
    ) -> list[ForecastResult]: ...

class Var:
    def __init__(self, lags: int) -> None: ...
    def fit(self, series: list[list[float]]) -> VarResult: ...

def sarima_forecast_standard_errors(
    ar: list[float],
    ma: list[float],
    d: int,
    seasonal_ar: list[float],
    seasonal_ma: list[float],
    ds: int,
    s: int,
    sigma2: float,
    steps: int,
) -> list[float]: ...

def acf(series: list[float], max_lag: int) -> list[float]: ...
def pacf(
    series: list[float], max_lag: int, method: str = "yule_walker"
) -> list[float]: ...

class LjungBoxResult:
    lag: int
    statistic: float
    p_value: float

def ljung_box(series: list[float], max_lag: int) -> list[LjungBoxResult]: ...

class AdfResult:
    statistic: float
    p_value: float
    lags: int
    n: int
    critical_values: tuple[float, float, float]

def adf_test(y: list[float], lags: int) -> AdfResult: ...

class KpssResult:
    statistic: float
    lags: int
    n: int
    critical_values: tuple[float, float, float]
    trend: bool

def kpss_test(y: list[float], lags: int, trend: bool = False) -> KpssResult: ...

class GrangerCausalityResult:
    lag: int
    f_statistic: float
    p_value: float
    ssr_restricted: float
    ssr_unrestricted: float
    df_num: int
    df_den: int

def granger_causality(y: list[float], x: list[float], lag: int) -> GrangerCausalityResult: ...

class EngleGrangerResult:
    stage1_coefficients: list[float]
    stage1_residuals: list[float]
    adf_statistic: float
    adf_lags: int
    p_value: float
    critical_values: tuple[float, float, float]

def engle_granger(y: list[float], x: list[float], lags: int) -> EngleGrangerResult: ...

class PanelOls:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def within_df(self, enabled: bool) -> None: ...
    def cluster_entity(self) -> None: ...
    def cluster(self, groups: list[int]) -> None: ...
    def robust(self) -> None: ...
    def fit_entity_fe(
        self, x: list[list[float]], y: list[float], entities: list[int]
    ) -> OlsResult: ...
    def fit_time_fe(
        self, x: list[list[float]], y: list[float], times: list[int]
    ) -> OlsResult: ...
    def fit_two_way_fe(
        self,
        x: list[list[float]],
        y: list[float],
        entities: list[int],
        times: list[int],
    ) -> OlsResult: ...
    def fit_random_effects(
        self, x: list[list[float]], y: list[float], entities: list[int]
    ) -> PanelReResult: ...
    def hausman_test(
        self, x: list[list[float]], y: list[float], entities: list[int]
    ) -> HausmanResult: ...

class PanelReResult:
    coefficients: list[float]
    std_errors: list[float]
    t_statistics: list[float]
    p_values: list[float]
    covariance_matrix: list[list[float]]
    r_squared: float
    adj_r_squared: float
    ssr: float
    sigma2_e: float
    sigma2_u: float
    theta: list[float]
    entities: list[int]
    n: int
    n_entities: int
    k: int
    feature_names: list[str]
    fitted_values: list[float]
    residuals: list[float]

class HausmanResult:
    statistic: float
    df: int
    p_value: float
    diff: list[float]

class DataFrame:
    def __init__(self) -> None: ...
    def add_column(self, name: str, values: list[float]) -> None: ...
    def add_categorical_column(self, name: str, values: list[str]) -> None: ...
    def ols(self, formula: str) -> OlsResult: ...
    def fit_ols(self, formula: str) -> "OlsFormulaFit": ...
    def fit_logistic(self, formula: str) -> "LogisticFormulaFit": ...
    def fit_probit(self, formula: str) -> "ProbitFormulaFit": ...
    def fit_negative_binomial(self, formula: str) -> "NegativeBinomialFormulaFit": ...
    def fit_glm(self, formula: str, family: str) -> "GlmFormulaFit": ...
    def glm(self, formula: str, family: str) -> object: ...
    def nrows(self) -> int: ...
    def column(self, name: str) -> list[float]: ...
    def categorical_column(self, name: str) -> list[str]: ...
    def drop_missing(self) -> "DataFrame": ...
    def wls(self, formula: str, weights: str) -> OlsResult: ...
    def quantile(self, formula: str, quantile: float) -> QuantileRegressionResult: ...
    def logistic(self, formula: str) -> LogisticResult: ...
    def poisson(self, formula: str) -> PoissonResult: ...
    def probit(self, formula: str) -> ProbitResult: ...
    def negative_binomial(self, formula: str) -> NegativeBinomialResult: ...
    def multinomial(self, formula: str) -> MultinomialLogitResult: ...
    def ordered_logit(self, formula: str) -> OrderedLogitResult: ...
    def zip(self, formula: str) -> ZeroInflatedPoissonResult: ...
    def gamma(self, formula: str) -> GammaResult: ...
    def inverse_gaussian(self, formula: str) -> InverseGaussianResult: ...
    def robust(self, formula: str) -> RobustLinearResult: ...
    def panel_fe(self, formula: str, entity: str) -> OlsResult: ...
    def panel_time_fe(self, formula: str, time: str) -> OlsResult: ...
    def panel_re(self, formula: str, entity: str) -> PanelReResult: ...
    def mixed(self, formula: str, group: str) -> MixedLinearResult: ...

class Prediction:
    mean: list[float]
    se: Optional[list[float]]
    lower: Optional[list[float]]
    upper: Optional[list[float]]

class OlsFormulaFit:
    @property
    def result(self) -> OlsResult: ...
    def predict(self, frame: DataFrame) -> Prediction: ...
    def predict_interval(self, frame: DataFrame, alpha: float) -> Prediction: ...

class LogisticFormulaFit:
    @property
    def result(self) -> LogisticResult: ...
    def predict(self, frame: DataFrame) -> Prediction: ...
    def predict_interval(self, frame: DataFrame, alpha: float) -> Prediction: ...

class ProbitFormulaFit:
    @property
    def result(self) -> ProbitResult: ...
    def predict(self, frame: DataFrame) -> Prediction: ...
    def predict_interval(self, frame: DataFrame, alpha: float) -> Prediction: ...

class NegativeBinomialFormulaFit:
    @property
    def result(self) -> NegativeBinomialResult: ...
    def predict(self, frame: DataFrame) -> Prediction: ...
    def predict_interval(self, frame: DataFrame, alpha: float) -> Prediction: ...

class GlmFormulaFit:
    result: object
    def predict(self, frame: DataFrame) -> Prediction: ...
    def predict_interval(self, frame: DataFrame, alpha: float) -> Prediction: ...

class QuantileRegressionResult:
    quantile: float
    coefficients: list[float]
    std_errors: list[float]
    z_statistics: list[float]
    p_values: list[float]
    fitted_values: list[float]
    residuals: list[float]
    objective: float
    pseudo_r1: float
    sparsity: float
    n: int
    df_resid: int
    iterations: int
    converged: bool
    feature_names: list[str]
    def predict(self, x: list[list[float]]) -> list[float]: ...
    def confidence_intervals(self, alpha: float) -> list[tuple[float, float]]: ...

class QuantileRegression:
    def __init__(
        self, quantile: float = 0.5, feature_names: list[str] | None = None
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> QuantileRegressionResult: ...

class SarimaResult:
    ar_coefficients: list[float]
    ma_coefficients: list[float]
    seasonal_ar: list[float]
    seasonal_ma: list[float]
    intercept: float
    residuals: list[float]
    fitted_values: list[float]
    sigma2: float
    log_likelihood: float
    aic: float
    bic: float
    n: int
    def forecast(self, history: list[float], steps: int) -> list[float]: ...
    def forecast_with_ci(
        self, history: list[float], steps: int, alpha: float
    ) -> ForecastResult: ...

class Sarima:
    def __init__(
        self,
        p: int,
        d: int,
        q: int,
        ps: int,
        ds: int,
        qs: int,
        s: int,
        exact_mle: bool = False,
        max_iter: Optional[int] = None,
    ) -> None: ...
    def fit(self, y: list[float]) -> SarimaResult: ...

class SarimaxResult:
    exog_coefficients: list[float]
    exog_names: list[str]
    sarima: SarimaResult

class Sarimax:
    def __init__(
        self,
        p: int,
        d: int,
        q: int,
        ps: int,
        ds: int,
        qs: int,
        s: int,
        exact_mle: bool = False,
        max_iter: Optional[int] = None,
    ) -> None: ...
    def fit(self, y: list[float], x: list[list[float]]) -> SarimaxResult: ...

class VecmResult:
    eigenvalues: list[float]
    beta: list[list[float]]
    alpha: list[list[float]]
    gamma: list[list[list[float]]]
    trace_statistics: list[float]
    k: int
    rank: int
    n: int

class Vecm:
    def __init__(self, lags: int, rank: int) -> None: ...
    def fit(self, series: list[list[float]]) -> VecmResult: ...

class VarmaxResult:
    coefficients: list[list[float]]
    ma_coefficients: list[list[list[float]]]
    sigma: list[list[float]]
    residuals: list[list[float]]
    k: int
    k_x: int
    lags: int
    ma_lags: int
    n: int
    log_likelihood: float
    aic: float
    bic: float
    def forecast(
        self, history: list[list[float]], exog_future: list[list[float]]
    ) -> list[list[float]]: ...
    def forecast_with_ci(
        self,
        history: list[list[float]],
        exog_future: list[list[float]],
        alpha: float,
    ) -> list[ForecastResult]: ...

class Varmax:
    def __init__(self, lags: int, ma_lags: int = 0) -> None: ...
    def fit(
        self, series: list[list[float]], exog: list[list[float]]
    ) -> VarmaxResult: ...

class TTestResult:
    statistic: float
    p_value: float
    df: float
    mean_diff: float
    conf_interval: tuple[float, float]
    test_name: str

def ttest_one_sample(data: list[float], mu: float) -> TTestResult: ...
def ttest_two_sample(a: list[float], b: list[float]) -> TTestResult: ...
def ttest_paired(before: list[float], after: list[float]) -> TTestResult: ...

class ChiSqResult:
    statistic: float
    p_value: float
    df: float

def chisq_goodness_of_fit(
    observed: list[float], expected: Optional[list[float]] = None
) -> ChiSqResult: ...
def chisq_independence(table: list[list[float]]) -> ChiSqResult: ...

class MannWhitneyResult:
    u_statistic: float
    p_value: float
    n1: int
    n2: int

def mann_whitney(a: list[float], b: list[float]) -> MannWhitneyResult: ...

class KruskalWallisResult:
    h_statistic: float
    p_value: float
    df: int
    group_sizes: list[int]

def kruskal_wallis(groups: list[list[float]]) -> KruskalWallisResult: ...

class KsResult:
    statistic: float
    p_value: float
    n: int

def ks_one_sample(
    data: list[float], mean: Optional[float] = None, std: Optional[float] = None
) -> KsResult: ...
def ks_two_sample(a: list[float], b: list[float]) -> KsResult: ...

class ShapiroWilkResult:
    w_statistic: float
    p_value: float
    n: int

def shapiro_wilk(data: list[float]) -> ShapiroWilkResult: ...

class WilcoxonSignedRankResult:
    w_plus: float
    w_minus: float
    statistic: float
    p_value: float
    n: int

def wilcoxon_signed_rank(
    a: list[float], b: list[float]
) -> WilcoxonSignedRankResult: ...

class SignTestResult:
    positives: int
    negatives: int
    zeros: int
    p_value: float

def sign_test(a: list[float], b: list[float]) -> SignTestResult: ...

class AndersonDarlingResult:
    statistic: float
    adjusted: float
    p_value: float
    n: int

def anderson_darling(data: list[float]) -> AndersonDarlingResult: ...

class LillieforsResult:
    statistic: float
    p_value: float
    n: int

def lilliefors(data: list[float]) -> LillieforsResult: ...

class AnovaResult:
    f_statistic: float
    p_value: float
    df_between: float
    df_within: float
    ss_between: float
    ss_within: float
    ms_between: float
    ms_within: float

def anova_one_way(groups: list[list[float]]) -> AnovaResult: ...

class TwoWayAnovaRow:
    source: str
    df: float
    sum_sq: float
    mean_sq: float
    f_statistic: float
    p_value: float

class TwoWayAnovaResult:
    rows: list[TwoWayAnovaRow]
    residual_df: float
    residual_ss: float
    residual_ms: float
    ss_type: str

def anova_two_way(
    y: list[float],
    factor_a: list[str],
    factor_b: list[str],
    ss_type: str = "2",
) -> TwoWayAnovaResult: ...

class MultiTestResult:
    reject: list[bool]
    p_values_corrected: list[float]
    alpha: float
    method: str
    alpha_bonferroni: float
    alpha_sidak: float

def multicomp_adjust(
    p_values: list[float], alpha: float, method: str
) -> MultiTestResult: ...

class TukeyComparison:
    group_a: str
    group_b: str
    mean_diff: float
    std_error: float
    q_statistic: float
    p_value: float
    conf_low: float
    conf_high: float
    reject: bool

class TukeyHsdResult:
    comparisons: list[TukeyComparison]
    alpha: float
    df_within: float
    mse_within: float
    q_critical: float

def tukey_hsd(
    groups: list[list[float]],
    alpha: float = 0.05,
    names: Optional[list[str]] = None,
) -> TukeyHsdResult: ...
def studentized_range_cdf(q: float, k: float, nu: float) -> float: ...
def studentized_range_p_value(q: float, k: float, nu: float) -> float: ...
def studentized_range_critical_value(alpha: float, k: float, nu: float) -> float: ...

class WaldTestResult:
    chi2_statistic: float
    chi2_p_value: float
    f_statistic: float
    f_p_value: float
    df_num: int
    df_den: Optional[int]
    r_beta: list[float]
    q: list[float]

def wald_linear(
    beta: list[float],
    cov: list[list[float]],
    r: list[list[float]],
    q: list[float],
    df_resid: Optional[int] = None,
) -> WaldTestResult: ...

class Table2x2Result:
    a: float
    b: float
    c: float
    d: float
    odds_ratio: float
    risk_ratio: float
    risk_difference: float
    log_odds_ratio_se: float

def table2x2(table: list[list[float]]) -> Table2x2Result: ...
def odds_ratio_ci(table: list[list[float]], alpha: float) -> tuple[float, float]: ...

class McNemarResult:
    statistic: float
    p_value: float
    discordant_pairs: float

def mcnemar(table: list[list[float]], correction: bool = True) -> McNemarResult: ...

class CmhResult:
    statistic: float
    p_value: float
    common_odds_ratio: float
    strata: int

def cochran_mantel_haenszel(
    strata: list[list[list[float]]],
) -> CmhResult: ...

class VifResult:
    variable: str
    r_squared: float
    vif: float

def variance_inflation_factors(
    x: list[list[float]], names: Optional[list[str]] = None
) -> list[VifResult]: ...

class DiagnosticTestResult:
    statistic: float
    p_value: float
    f_statistic: Optional[float]
    f_p_value: Optional[float]

def breusch_pagan(
    residuals: list[float], x: list[list[float]]
) -> DiagnosticTestResult: ...
def white_test(
    residuals: list[float], x: list[list[float]]
) -> DiagnosticTestResult: ...
def reset_test(
    y: list[float], x: list[list[float]], powers: list[int]
) -> DiagnosticTestResult: ...

class GamResult:
    ols: OlsResult
    lambda_: Optional[float]
    edf: Optional[float]
    gcv: Optional[float]
    def predict(self, x: list[list[float]]) -> list[float]: ...

class Gam:
    def __init__(self) -> None: ...
    def linear(self, column: int) -> None: ...
    def smooth(self, column: int, knots: list[float], degree: int = 3) -> None: ...
    def no_intercept(self) -> None: ...
    def penalized(self, lambda_: Optional[float] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> GamResult: ...

class LogisticGamResult:
    logistic: LogisticResult
    def predict(self, x: list[list[float]]) -> list[float]: ...

class LogisticGam:
    def __init__(self) -> None: ...
    def linear(self, column: int) -> None: ...
    def smooth(self, column: int, knots: list[float], degree: int = 3) -> None: ...
    def no_intercept(self) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> LogisticGamResult: ...

class PoissonGamResult:
    poisson: PoissonResult
    def predict(self, x: list[list[float]]) -> list[float]: ...

class PoissonGam:
    def __init__(self) -> None: ...
    def linear(self, column: int) -> None: ...
    def smooth(self, column: int, knots: list[float], degree: int = 3) -> None: ...
    def no_intercept(self) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> PoissonGamResult: ...

class IvRegressionResult:
    coefficients: list[float]
    std_errors: list[float]
    t_statistics: list[float]
    p_values: list[float]
    fitted_values: list[float]
    residuals: list[float]
    r_squared: float
    ssr: float
    mse_resid: float
    n: int
    k: int
    instruments: int
    df_resid: int
    overidentification_df: int
    feature_names: list[str]
    def predict(self, x: list[list[float]]) -> list[float]: ...

class Iv2Sls:
    def __init__(
        self, no_intercept: bool = False, feature_names: Optional[list[str]] = None
    ) -> None: ...
    def fit(
        self,
        x: list[list[float]],
        y: list[float],
        instruments: list[list[float]],
    ) -> IvRegressionResult: ...

class LocalLevelResult:
    level: list[float]
    fitted_values: list[float]
    log_likelihood: float
    def forecast(self, steps: int) -> list[float]: ...

class LocalLevelModel:
    def __init__(
        self,
        observation_variance: float,
        level_variance: float,
        initial_level: Optional[float] = None,
        initial_variance: Optional[float] = None,
    ) -> None: ...
    def fit(self, y: list[float]) -> LocalLevelResult: ...

class ManovaResult:
    wilks_lambda: float
    f_statistic: float
    p_value: float
    df_hypothesis: float
    df_error: float
    groups: int
    responses: int

def one_way_manova(groups: list[list[list[float]]]) -> ManovaResult: ...

class PcaResult:
    components: list[list[float]]
    explained_variance: list[float]
    explained_variance_ratio: list[float]
    mean: list[float]
    def transform(self, x: list[list[float]], components: int) -> list[list[float]]: ...

def pca(x: list[list[float]]) -> PcaResult: ...

class ImputationResult:
    data: list[list[float]]
    column_means: list[float]
    imputed_cells: int

class MiceImputer:
    def __init__(self, iterations: int = 5) -> None: ...
    def mean_impute(self, data: list[list[Optional[float]]]) -> ImputationResult: ...
    def fit_transform(self, data: list[list[Optional[float]]]) -> ImputationResult: ...

class IpwResult:
    ate: float
    att: float
    treated_mean: float
    control_mean: float
    propensity_scores: list[float]
    propensity_model: LogisticResult

class BalanceDiagnostic:
    column: int
    treated_mean: float
    control_mean: float
    standardized_mean_difference: float

class PropensityScore:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], treatment: list[float]) -> LogisticResult: ...
    def ipw(
        self, x: list[list[float]], treatment: list[float], outcome: list[float]
    ) -> IpwResult: ...

def balance_diagnostics(
    x: list[list[float]], treatment: list[float]
) -> list[BalanceDiagnostic]: ...

class RegressionMetricsResult:
    mae: float
    mse: float
    rmse: float
    mape: float
    r_squared: float

def regression_metrics(y_true: list[float], y_pred: list[float]) -> RegressionMetricsResult: ...

class ConfusionMatrixResult:
    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int

def confusion_matrix(
    y_true: list[float], probabilities: list[float], threshold: float
) -> ConfusionMatrixResult: ...

class BootstrapIntervalResult:
    estimate: float
    lower: float
    upper: float

def bootstrap_mean_interval(
    data: list[float], resamples: int, alpha: float
) -> BootstrapIntervalResult: ...

class RobustLinearResult:
    fit: OlsResult
    weights: list[float]
    iterations: int
    robust_std_errors: list[float]
    robust_t_statistics: list[float]
    robust_p_values: list[float]

class RobustLinearModel:
    def __init__(
        self,
        tuning: float = 1.345,
        max_iter: int = 50,
        feature_names: Optional[list[str]] = None,
        norm: Optional[str] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> RobustLinearResult: ...

class AftResult:
    distribution: str
    feature_names: list[str]
    coefficients: list[float]
    std_errors: list[float]
    scale: float
    log_scale_std_error: Optional[float]
    log_likelihood: float
    n_obs: int
    n_events: int
    def predict_log_time(self, x: list[list[float]]) -> list[float]: ...
    def predict_median_time(self, x: list[list[float]]) -> list[float]: ...
    def print_summary(self) -> None: ...

class AftRegression:
    def __init__(
        self,
        distribution: str,
        feature_names: Optional[list[str]] = None,
        max_iter: int = 200,
    ) -> None: ...
    def fit(
        self, times: list[float], events: list[int], x: list[list[float]]
    ) -> AftResult: ...

class PlsResult:
    feature_names: list[str]
    n_components: int
    coefficients: list[float]
    intercept: float
    x_scores: list[list[float]]
    x_loadings: list[list[float]]
    explained_variance_ratio: list[float]
    def predict(self, x: list[list[float]]) -> list[float]: ...

class PlsRegression:
    def __init__(
        self,
        n_components: int,
        feature_names: Optional[list[str]] = None,
        scale: bool = True,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> PlsResult: ...

class KMeansResult:
    centroids: list[list[float]]
    labels: list[int]
    inertia: float
    n_iter: int
    def predict(self, x: list[list[float]]) -> list[int]: ...

class KMeans:
    def __init__(
        self,
        k: int,
        max_iter: int = 300,
        n_init: int = 10,
        seed: Optional[int] = None,
    ) -> None: ...
    def fit(self, x: list[list[float]]) -> KMeansResult: ...

class AgglomerativeResult:
    @property
    def merges(self) -> list[tuple[int, int, float, int]]: ...
    def labels(self, n_clusters: int) -> list[int]: ...

class AgglomerativeClustering:
    def __init__(self, linkage: str = "ward") -> None: ...
    def fit(self, x: list[list[float]]) -> AgglomerativeResult: ...

class DecisionTreeResult:
    feature_importances: list[float]
    def predict(self, x: list[list[float]]) -> list[float]: ...

class DecisionTreeRegressor:
    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> DecisionTreeResult: ...

class DecisionTreeClassifier:
    def __init__(
        self,
        max_depth: int = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> DecisionTreeResult: ...

class RandomForestResult:
    feature_importances: list[float]
    def predict(self, x: list[list[float]]) -> list[float]: ...

class RandomForest:
    def __init__(
        self,
        n_trees: int = 100,
        classifier: bool = False,
        max_depth: int = 10,
        min_samples_leaf: int = 1,
        max_features: Optional[int] = None,
        seed: int = 42,
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> RandomForestResult: ...

def k_fold_split(
    n: int, k: int, shuffle: bool = False, seed: int = 0
) -> list[tuple[list[int], list[int]]]: ...
def train_test_split(
    n: int, test_fraction: float = 0.25, shuffle: bool = False, seed: int = 0
) -> tuple[list[int], list[int]]: ...
def bootstrap_statistic_interval(
    data: list[float],
    statistic: Callable[[list[float]], float],
    resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapIntervalResult: ...
def permutation_test(
    group_a: list[float],
    group_b: list[float],
    statistic: Callable[[list[float], list[float]], float],
    n_permutations: int = 2000,
    seed: int = 0,
) -> tuple[float, float]: ...

class AutoArimaResult:
    best_order: tuple[int, int, int]
    best_fit: ArimaResult
    candidates: list[tuple[tuple[int, int, int], float]]

def auto_arima(
    y: list[float],
    max_p: int = 5,
    max_d: int = 2,
    max_q: int = 5,
    criterion: str = "aic",
) -> AutoArimaResult: ...

def pearson(x: list[float], y: list[float]) -> float: ...
def spearman(x: list[float], y: list[float]) -> float: ...
def correlation_matrix(variables: list[list[float]]) -> list[list[float]]: ...

class Summary:
    n: int
    mean: float
    std: float
    variance: float
    min: float
    max: float
    median: float
    q1: float
    q3: float
    skewness: float
    kurtosis: float

def describe(data: list[float]) -> Summary: ...

class ExponentialSmoothingResult:
    alpha: float
    beta: float
    gamma: float
    phi: float
    level: float
    trend: float
    season: list[float]
    fitted_values: list[float]
    residuals: list[float]
    sse: float
    aic: float
    bic: float
    n: int
    def forecast(self, steps: int) -> list[float]: ...

class ExponentialSmoothing:
    def __init__(self) -> None: ...
    def with_trend(self) -> None: ...
    def damped(self, damped: bool) -> None: ...
    def with_seasonal(self, kind: str, period: int) -> None: ...
    def smoothing_level(self, alpha: Optional[float] = None) -> None: ...
    def smoothing_trend(self, beta: Optional[float] = None) -> None: ...
    def smoothing_seasonal(self, gamma: Optional[float] = None) -> None: ...
    def damping_trend(self, phi: Optional[float] = None) -> None: ...
    def initial_level(self, level: Optional[float] = None) -> None: ...
    def initial_trend(self, trend: Optional[float] = None) -> None: ...
    def initial_seasonal(self, seasonal: Optional[list[float]] = None) -> None: ...
    def fit(self, y: list[float]) -> ExponentialSmoothingResult: ...

class SimpleExpSmoothing:
    def __init__(self) -> None: ...
    def smoothing_level(self, alpha: Optional[float] = None) -> None: ...
    def initial_level(self, level: Optional[float] = None) -> None: ...
    def fit(self, y: list[float]) -> ExponentialSmoothingResult: ...

class DecompositionResult:
    observed: list[float]
    trend: list[float]
    seasonal: list[float]
    resid: list[float]
    period: int

def seasonal_decompose(
    y: list[float], period: int, model: str = "additive"
) -> DecompositionResult: ...

class StlResult:
    observed: list[float]
    trend: list[float]
    seasonal: list[float]
    resid: list[float]
    weights: list[float]
    period: int

class Stl:
    def __init__(self, period: int, robust: bool = False) -> None: ...
    def fit(self, y: list[float]) -> StlResult: ...

class TTestPower:
    def __init__(self) -> None: ...
    def power(
        self, effect_size: float, nobs: float, alpha: float, alternative: str = "two-sided"
    ) -> float: ...
    def solve_nobs(
        self, effect_size: float, power: float, alpha: float, alternative: str = "two-sided"
    ) -> float: ...

class TTestIndPower:
    def __init__(self) -> None: ...
    def power(
        self,
        effect_size: float,
        nobs1: float,
        alpha: float,
        ratio: float = 1.0,
        alternative: str = "two-sided",
    ) -> float: ...
    def solve_nobs(
        self,
        effect_size: float,
        power: float,
        alpha: float,
        ratio: float = 1.0,
        alternative: str = "two-sided",
    ) -> float: ...

class NormalIndPower:
    def __init__(self) -> None: ...
    def power(
        self,
        effect_size: float,
        nobs1: float,
        alpha: float,
        ratio: float = 1.0,
        alternative: str = "two-sided",
    ) -> float: ...
    def solve_nobs(
        self,
        effect_size: float,
        power: float,
        alpha: float,
        ratio: float = 1.0,
        alternative: str = "two-sided",
    ) -> float: ...

class FTestAnovaPower:
    def __init__(self) -> None: ...
    def power(self, effect_size: float, nobs: float, alpha: float, k_groups: float) -> float: ...
    def solve_nobs(
        self, effect_size: float, power: float, alpha: float, k_groups: float
    ) -> float: ...

def noncentral_t_cdf(t: float, df: float, nc: float) -> float: ...
def noncentral_f_cdf(f: float, df1: float, df2: float, nc: float) -> float: ...

class ProportionsZTestResult:
    statistic: float
    p_value: float
    proportions: list[float]

def proportions_ztest(
    counts: list[int],
    nobs: list[int],
    value: Optional[float] = None,
    alternative: str = "two-sided",
) -> ProportionsZTestResult: ...
def proportion_confint(
    count: int, nobs: int, alpha: float, method: str = "normal"
) -> tuple[float, float]: ...
def proportion_effectsize(prop1: float, prop2: float) -> float: ...

class PlotOptions:
    width: int
    height: int
    title: str
    x_label: str
    y_label: str
    color: str
    background: str
    def __init__(
        self,
        width: int = 720,
        height: int = 420,
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        color: str = "#2563eb",
        background: str = "#ffffff",
    ) -> None: ...

def line_plot_svg(y: list[float], options: Optional[PlotOptions] = None) -> str: ...
def scatter_plot_svg(
    x: list[float], y: list[float], options: Optional[PlotOptions] = None
) -> str: ...
def residual_plot_svg(
    fitted: list[float], residuals: list[float], options: Optional[PlotOptions] = None
) -> str: ...
def acf_plot_svg(acf: list[float], options: Optional[PlotOptions] = None) -> str: ...

class Plot:
    def __init__(self) -> None: ...
    def title(self, title: str) -> None: ...
    def xlabel(self, label: str) -> None: ...
    def ylabel(self, label: str) -> None: ...
    def width(self, width: float) -> None: ...
    def height(self, height: float) -> None: ...
    def line(self, x: list[float], y: list[float], label: str = "") -> None: ...
    def scatter(self, x: list[float], y: list[float], label: str = "") -> None: ...
    def bar(self, x: list[float], heights: list[float], label: str = "") -> None: ...
    def step(self, x: list[float], y: list[float], label: str = "") -> None: ...
    def band(self, x: list[float], lo: list[float], hi: list[float]) -> None: ...
    def hline(self, y: float, dashed: bool = False) -> None: ...
    def to_svg(self) -> str: ...
    def save(self, path: str) -> None: ...
