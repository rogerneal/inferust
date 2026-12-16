//! Parity tests for parametric AFT survival regression against an independent
//! scipy.optimize MLE reference (see `aft_regression` doc comments for the
//! log-likelihood derivations).

mod common;

use common::{as_f64_vec, assert_parity, check_scalar, check_vec, fixture_path};
use inferust::survival::AftRegression;
use std::fs;

fn load_fx(name: &str) -> serde_json::Value {
    let text = fs::read_to_string(fixture_path(name)).expect("read fixture");
    serde_json::from_str(&text).expect("parse fixture")
}

#[test]
fn parity_aft_weibull() {
    let fx = load_fx("aft_weibull");
    let ds = &fx["dataset"];
    let times = as_f64_vec(&ds["times"]);
    let events: Vec<u8> = ds["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect();
    let x: Vec<Vec<f64>> = ds["x"].as_array().unwrap().iter().map(as_f64_vec).collect();

    let fit = AftRegression::weibull()
        .fit(&times, &events, &x)
        .expect("Weibull AFT fit failed");

    assert_parity(
        "aft_weibull",
        vec![
            check_vec(
                "coefficients",
                &fit.coefficients,
                &as_f64_vec(&fx["params"]),
                1e-4,
            ),
            check_scalar("sigma", fit.scale, fx["sigma"].as_f64().unwrap(), 1e-4),
            check_scalar(
                "log_likelihood",
                fit.log_likelihood,
                fx["log_likelihood"].as_f64().unwrap(),
                1e-3,
            ),
        ],
    );
}

#[test]
fn parity_aft_lognormal() {
    let fx = load_fx("aft_lognormal");
    let ds = &fx["dataset"];
    let times = as_f64_vec(&ds["times"]);
    let events: Vec<u8> = ds["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect();
    let x: Vec<Vec<f64>> = ds["x"].as_array().unwrap().iter().map(as_f64_vec).collect();

    let fit = AftRegression::log_normal()
        .fit(&times, &events, &x)
        .expect("LogNormal AFT fit failed");

    assert_parity(
        "aft_lognormal",
        vec![
            check_vec(
                "coefficients",
                &fit.coefficients,
                &as_f64_vec(&fx["params"]),
                1e-4,
            ),
            check_scalar("sigma", fit.scale, fx["sigma"].as_f64().unwrap(), 1e-4),
            check_scalar(
                "log_likelihood",
                fit.log_likelihood,
                fx["log_likelihood"].as_f64().unwrap(),
                1e-3,
            ),
        ],
    );
}

#[test]
fn parity_aft_exponential() {
    let fx = load_fx("aft_exponential");
    let ds = &fx["dataset"];
    let times = as_f64_vec(&ds["times"]);
    let events: Vec<u8> = ds["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u8)
        .collect();
    let x: Vec<Vec<f64>> = ds["x"].as_array().unwrap().iter().map(as_f64_vec).collect();

    let fit = AftRegression::exponential()
        .fit(&times, &events, &x)
        .expect("Exponential AFT fit failed");

    // The exponential reference fixture's params are from an MLE whose
    // log-likelihood constant differs by the (parameter-independent) Jacobian
    // term sum(d_i * log t_i), so only coefficients/scale are compared here.
    assert_parity(
        "aft_exponential",
        vec![
            check_vec(
                "coefficients",
                &fit.coefficients,
                &as_f64_vec(&fx["params"]),
                1e-4,
            ),
            check_scalar("sigma", fit.scale, 1.0, 1e-12),
        ],
    );
}
