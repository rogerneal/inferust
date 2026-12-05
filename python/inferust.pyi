"""Type stubs for the inferust PyO3 bindings."""

from typing import Optional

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
    condition_number: float
    fitted_values: list[float]
    residuals: list[float]
    feature_names: list[str]
    def summary(self) -> str: ...

class Ols:
    def __init__(
        self, add_intercept: bool = True, feature_names: Optional[list[str]] = None
    ) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> OlsResult: ...

class Wls:
    def __init__(
        self, add_intercept: bool = True, feature_names: Optional[list[str]] = None
    ) -> None: ...
    def fit(
        self, x: list[list[float]], y: list[float], weights: list[float]
    ) -> OlsResult: ...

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

class Gamma:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
    def fit(self, x: list[list[float]], y: list[float]) -> GammaResult: ...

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

class KaplanMeier:
    def __init__(self) -> None: ...
    def fit(self, times: list[float], events: list[int]) -> KaplanMeierResult: ...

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
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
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

class Arima:
    def __init__(self, p: int, d: int, q: int, exact_mle: bool = False) -> None: ...
    def fit(self, y: list[float]) -> ArimaResult: ...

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

class Var:
    def __init__(self, lags: int) -> None: ...
    def fit(self, series: list[list[float]]) -> VarResult: ...

class PanelOls:
    def __init__(self, feature_names: Optional[list[str]] = None) -> None: ...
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

class DataFrame:
    def __init__(self) -> None: ...
    def add_column(self, name: str, values: list[float]) -> None: ...
    def add_categorical_column(self, name: str, values: list[str]) -> None: ...
    def ols(self, formula: str) -> OlsResult: ...
    def glm(self, formula: str, family: str) -> object: ...
