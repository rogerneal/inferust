//! Parity test for PLS regression against `sklearn.cross_decomposition.PLSRegression`.
//!
//! Compared via predictions rather than raw `coef_`/`x_std_` internals,
//! which differ in parametrization details between implementations but must
//! agree on fitted values if both are a correct PLS (NIPALS) fit.

mod common;

use common::{as_f64_vec, assert_parity, check_vec, load_fixture, xy};
use inferust::pls::PlsRegression;

#[test]
fn parity_pls_predictions() {
    let fx = load_fixture("pls_regression");
    let (x, y) = xy(&fx);
    let n_components = fx["n_components"].as_u64().unwrap() as usize;

    let fit = PlsRegression::new(n_components)
        .fit(&x, &y)
        .expect("PLS fit failed");
    let preds = fit.predict(&x).expect("PLS predict failed");

    assert_parity(
        "pls_regression",
        vec![check_vec(
            "predictions",
            &preds,
            &as_f64_vec(&fx["predictions"]),
            1e-6,
        )],
    );
}
