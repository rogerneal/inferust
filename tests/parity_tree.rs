//! Parity test for the CART decision tree regressor against
//! `sklearn.tree.DecisionTreeRegressor`.

mod common;

use common::{as_f64_vec, assert_parity, check_vec, load_fixture, xy};
use inferust::tree::DecisionTreeRegressor;

#[test]
fn parity_decision_tree_regressor() {
    let fx = load_fixture("decision_tree_regressor");
    let (x, y) = xy(&fx);
    let max_depth = fx["max_depth"].as_u64().unwrap() as usize;

    let tree = DecisionTreeRegressor::new()
        .max_depth(max_depth)
        .fit(&x, &y)
        .expect("tree fit failed");
    let preds = tree.predict(&x).expect("predict failed");

    assert_parity(
        "decision_tree_regressor",
        vec![check_vec(
            "predictions",
            &preds,
            &as_f64_vec(&fx["predictions"]),
            1e-9,
        )],
    );
}
