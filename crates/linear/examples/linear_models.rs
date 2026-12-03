//! Fits every linear model on synthetic data and compares them.
//!
//! Run with `cargo run -p rubigo-linear --example linear_models`.

use rubigo_core::datasets::{make_blobs, make_regression};
use rubigo_core::metrics::{ConfusionMatrix, accuracy, log_loss, r2_score};
use rubigo_core::prelude::*;
use rubigo_linear::{ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge};

fn main() -> Result<()> {
    // Regression: 8 features, of which only the first 3 matter.
    let (data, mut weights) = make_regression(300, 8, 4.0, 0.5, 1);
    for w in &mut weights[3..] {
        *w = 0.0;
    }
    let mut rng = Rng::new(2);
    let targets = data
        .records()
        .matvec(&weights)
        .into_iter()
        .map(|v| v + 4.0 + rng.gaussian(0.0, 0.5))
        .collect();
    let data = Dataset::new(data.records().clone(), targets);
    let (train, test) = data.train_test_split(0.25, &mut rng);

    println!("Regression (true weights {})", format_weights(&weights));
    let report = |name: &str, coefficients: &[f64], intercept: f64, predictions: Vec<f64>| {
        println!(
            "  {name:<17} R² {:.4}  b {intercept:>6.3}  w {}",
            r2_score(test.targets(), &predictions),
            format_weights(coefficients)
        );
    };
    let ols = LinearRegression::params().fit(&train)?;
    report(
        "OLS",
        ols.coefficients(),
        ols.intercept(),
        ols.predict(test.records()),
    );
    let ridge = Ridge::params().alpha(10.0).fit(&train)?;
    report(
        "Ridge α=10",
        ridge.coefficients(),
        ridge.intercept(),
        ridge.predict(test.records()),
    );
    let lasso = Lasso::params().alpha(0.1).fit(&train)?;
    report(
        "Lasso α=0.1",
        lasso.coefficients(),
        lasso.intercept(),
        lasso.predict(test.records()),
    );
    let net = ElasticNet::params().alpha(0.1).l1_ratio(0.5).fit(&train)?;
    report(
        "ElasticNet α=0.1",
        net.coefficients(),
        net.intercept(),
        net.predict(test.records()),
    );
    println!(
        "  lasso zeroed {} of 8 weights in {} passes",
        lasso.coefficients().iter().filter(|&&w| w == 0.0).count(),
        lasso.n_iter()
    );

    // Classification: four Gaussian blobs.
    let blobs = make_blobs(400, 4, 3, 1.5, 1);
    let (train, test) = blobs.stratified_split(0.25, &mut Rng::new(4));
    let model = LogisticRegression::params().alpha(1.0).fit(&train)?;
    let predicted = model.predict(test.records());
    println!(
        "\nLogistic regression: {} L-BFGS iterations (converged: {}), loss {:.4}",
        model.n_iter(),
        model.converged(),
        model.loss()
    );
    println!(
        "  test accuracy {:.3}, log-loss {:.4}",
        accuracy(test.targets(), &predicted),
        log_loss(test.targets(), &model.predict_proba(test.records()))
    );
    let labels: Vec<String> = (0..4).map(|c| c.to_string()).collect();
    println!(
        "{}",
        ConfusionMatrix::from_predictions(test.targets(), &predicted).render(&labels)
    );
    Ok(())
}

fn format_weights(weights: &[f64]) -> String {
    let parts: Vec<String> = weights.iter().map(|w| format!("{w:>6.2}")).collect();
    format!("[{}]", parts.join(" "))
}
