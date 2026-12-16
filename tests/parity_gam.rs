//! Parity tests for GaussianGam truncated-power splines.
//!
//! The fixture builds the same design matrix as ``src/gam.rs`` ``build_design``
//! and fits OLS with an intercept via statsmodels. Params / bse are closed-form.
//! Penalized GCV uses the same truncated-power design + log λ grid as Rust
//! (not statsmodels GLMGam, which uses different bases).

mod common;

use common::{as_f64, as_f64_vec, assert_parity, check_scalar, check_vec, load_fixture, xy};
use inferust::gam::{GaussianGam, LogisticGam, PoissonGam, SplineTerm};

#[test]
fn parity_gam_small() {
    let fx = load_fixture("gam_small");
    let (x, y) = xy(&fx);
    let knots = as_f64_vec(&fx["dataset"]["knots"]);

    let result = GaussianGam::new()
        .smooth(SplineTerm::cubic(0, knots).named("s(x)"))
        .fit(&x, &y)
        .expect("GAM fit failed");

    assert_parity(
        "gam_small",
        vec![
            check_vec(
                "params",
                &result.ols.coefficients,
                &as_f64_vec(&fx["params"]),
                1e-8,
            ),
            check_vec("bse", &result.ols.std_errors, &as_f64_vec(&fx["bse"]), 1e-8),
            check_scalar(
                "rsquared",
                result.ols.r_squared,
                as_f64(&fx["rsquared"]),
                1e-10,
            ),
        ],
    );
}

#[test]
fn parity_gam_penalized_gcv() {
    let fx = load_fixture("gam_penalized_gcv");
    let (x, y) = xy(&fx);
    let knots = as_f64_vec(&fx["dataset"]["knots"]);

    let result = GaussianGam::new()
        .smooth(SplineTerm::cubic(0, knots).named("s(x)"))
        .penalized()
        .fit(&x, &y)
        .expect("penalized GAM fit failed");

    assert_parity(
        "gam_penalized_gcv",
        vec![
            check_vec(
                "params",
                &result.ols.coefficients,
                &as_f64_vec(&fx["params"]),
                1e-8,
            ),
            check_scalar(
                "lambda",
                result.lambda.expect("lambda"),
                as_f64(&fx["lambda"]),
                1e-10,
            ),
            check_scalar("edf", result.edf.expect("edf"), as_f64(&fx["edf"]), 1e-8),
            check_scalar("gcv", result.gcv.expect("gcv"), as_f64(&fx["gcv"]), 1e-8),
            check_scalar("ssr", result.ols.ssr, as_f64(&fx["ssr"]), 1e-8),
        ],
    );
}

/// `LogisticGam` against `statsmodels.GLM(..., family=Binomial())` fit on the
/// identical truncated-power design (unpenalized only, so no basis mismatch).
#[test]
fn parity_gam_binomial() {
    let fx = load_fixture("gam_binomial");
    let (x, y) = xy(&fx);
    let knots = as_f64_vec(&fx["dataset"]["knots"]);
    let degree = fx["dataset"]["degree"].as_u64().expect("degree") as usize;

    let result = LogisticGam::new()
        .smooth(SplineTerm::new(0, knots, degree))
        .fit(&x, &y)
        .expect("LogisticGam fit failed");

    assert_parity(
        "gam_binomial",
        vec![
            check_vec(
                "params",
                &result.logistic.coefficients,
                &as_f64_vec(&fx["params"]),
                1e-5,
            ),
            check_vec(
                "bse",
                &result.logistic.std_errors,
                &as_f64_vec(&fx["bse"]),
                1e-5,
            ),
            check_scalar(
                "llf",
                result.logistic.log_likelihood,
                as_f64(&fx["llf"]),
                1e-5,
            ),
        ],
    );
}

/// `PoissonGam` against `statsmodels.GLM(..., family=Poisson())` fit on the
/// identical truncated-power design (unpenalized only, so no basis mismatch).
#[test]
fn parity_gam_poisson() {
    let fx = load_fixture("gam_poisson");
    let (x, y) = xy(&fx);
    let knots = as_f64_vec(&fx["dataset"]["knots"]);
    let degree = fx["dataset"]["degree"].as_u64().expect("degree") as usize;

    let result = PoissonGam::new()
        .smooth(SplineTerm::new(0, knots, degree))
        .fit(&x, &y)
        .expect("PoissonGam fit failed");

    assert_parity(
        "gam_poisson",
        vec![
            check_vec(
                "params",
                &result.poisson.coefficients,
                &as_f64_vec(&fx["params"]),
                1e-5,
            ),
            check_vec(
                "bse",
                &result.poisson.std_errors,
                &as_f64_vec(&fx["bse"]),
                1e-5,
            ),
            check_scalar(
                "llf",
                result.poisson.log_likelihood,
                as_f64(&fx["llf"]),
                1e-5,
            ),
        ],
    );
}
