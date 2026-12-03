//! Compares the three naive Bayes classifiers on data suited to each.
//!
//! Run with `cargo run -p rubigo-bayes --example naive_bayes`.

use rubigo_bayes::{BernoulliNb, GaussianNb, MultinomialNb};
use rubigo_core::datasets::make_blobs;
use rubigo_core::metrics::{accuracy, log_loss};
use rubigo_core::prelude::*;

/// Word-count "documents" drawn from one topic distribution per class.
fn documents(n: usize, rng: &mut Rng) -> Dataset<usize> {
    let topics = [
        [0.40, 0.30, 0.10, 0.10, 0.05, 0.05],
        [0.05, 0.10, 0.40, 0.30, 0.10, 0.05],
        [0.05, 0.05, 0.10, 0.10, 0.30, 0.40],
    ];
    let mut rows = Vec::with_capacity(n);
    let mut targets = Vec::with_capacity(n);
    for i in 0..n {
        let class = i % topics.len();
        let mut counts = [0.0; 6];
        for _ in 0..15 {
            counts[rng.weighted_index(&topics[class])] += 1.0;
        }
        rows.push(counts);
        targets.push(class);
    }
    Dataset::new(Matrix::from_rows(&rows), targets)
        .with_target_names(["sport", "politics", "science"])
}

fn report(name: &str, test: &Dataset<usize>, predictions: &[usize], proba: &Matrix) {
    println!(
        "{name:<14} accuracy {:.3}   log loss {:.3}",
        accuracy(test.targets(), predictions),
        log_loss(test.targets(), proba)
    );
}

fn main() -> Result<()> {
    let mut rng = Rng::new(7);

    let (train, test) = make_blobs(600, 4, 3, 2.5, 1).train_test_split(0.25, &mut rng);
    let gaussian = GaussianNb::params().fit(&train)?;
    let predictions = gaussian.predict(test.records());
    report(
        "GaussianNb",
        &test,
        &predictions,
        &gaussian.predict_proba(test.records()),
    );

    let (train, test) = documents(900, &mut rng).train_test_split(0.25, &mut rng);
    let multinomial = MultinomialNb::params().alpha(0.5).fit(&train)?;
    let predictions = multinomial.predict(test.records());
    report(
        "MultinomialNb",
        &test,
        &predictions,
        &multinomial.predict_proba(test.records()),
    );

    // The same documents reduced to "does the word occur at all?".
    let bernoulli = BernoulliNb::params().binarize(Some(0.0)).fit(&train)?;
    let predictions = bernoulli.predict(test.records());
    report(
        "BernoulliNb",
        &test,
        &predictions,
        &bernoulli.predict_proba(test.records()),
    );

    // Incremental learning: feed the Gaussian model in batches.
    let blobs = make_blobs(600, 4, 3, 2.5, 2);
    let batches = blobs.fold(4);
    let mut streaming = GaussianNb::params().fit(&batches[0].1)?;
    for (_, batch) in &batches[1..] {
        streaming.update(batch)?;
    }
    let batch_fit = GaussianNb::params().fit(&blobs)?;
    println!(
        "GaussianNb streamed over {} batches: training accuracy {:.3} (one batch: {:.3})",
        batches.len(),
        accuracy(blobs.targets(), &streaming.predict(blobs.records())),
        accuracy(blobs.targets(), &batch_fit.predict(blobs.records()))
    );
    Ok(())
}
