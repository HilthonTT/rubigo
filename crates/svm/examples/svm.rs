//! Kernel and linear SVMs on synthetic data.
//!
//! Run with `cargo run -p rubigo-svm --example svm`.

use rubigo_core::datasets::{make_blobs, make_circles, make_friedman1};
use rubigo_core::metrics::{accuracy, r2_score};
use rubigo_core::prelude::*;
use rubigo_svm::{Kernel, LinearSvc, Svc, Svr};

fn main() -> Result<()> {
    let mut rng = Rng::new(0);

    // Concentric circles: the RBF kernel separates them, a straight line cannot.
    let circles = make_circles(400, 0.5, 0.08, 1);
    let (train, test) = circles.train_test_split(0.3, &mut rng);
    for (name, kernel) in [("linear", Kernel::Linear), ("rbf", Kernel::default())] {
        let model = Svc::params().c(10.0).kernel(kernel).fit(&train)?;
        let score = accuracy(test.targets(), &model.predict(test.records()));
        println!(
            "SVC {name:>6} kernel on circles: accuracy {:.3}, {} support vectors",
            score,
            model.support().len()
        );
    }

    // Four blobs: one-vs-one kernel SVC against one-vs-rest linear SVC.
    let blobs = make_blobs(600, 4, 5, 2.0, 2);
    let (train, test) = blobs.stratified_split(0.3, &mut rng);
    let svc = Svc::params().fit(&train)?;
    let linear = LinearSvc::params().fit(&train)?;
    println!(
        "4 blobs: SVC accuracy {:.3} ({} pairwise classifiers), LinearSVC accuracy {:.3} ({} one-vs-rest)",
        accuracy(test.targets(), &svc.predict(test.records())),
        svc.class_pairs().len(),
        accuracy(test.targets(), &linear.predict(test.records())),
        linear.weights().rows(),
    );

    // Friedman #1 regression with ε-SVR.
    let friedman = make_friedman1(500, 5, 0.5, 3);
    let (train, test) = friedman.train_test_split(0.3, &mut rng);
    let svr = Svr::params().c(20.0).epsilon(0.2).fit(&train)?;
    println!(
        "Friedman #1: SVR r² {:.3} with {} support vectors (gamma {:.3})",
        r2_score(test.targets(), &svr.predict(test.records())),
        svr.support().len(),
        svr.kernel().gamma().unwrap_or_default()
    );
    Ok(())
}
