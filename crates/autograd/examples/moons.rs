//! Trains a multi-layer perceptron on the two-moons dataset, twice: first by hand with
//! the tensor API (modules, Adam, cross-entropy), then with the high-level
//! `MlpClassifier`.
//!
//! ```sh
//! cargo run --release -p rubigo-autograd --example moons
//! ```

use rubigo_autograd::loss::cross_entropy;
use rubigo_autograd::nn::{Linear, Module, Relu, Sequential};
use rubigo_autograd::optim::{Adam, Optimizer};
use rubigo_autograd::{MlpClassifier, Tensor, no_grad};
use rubigo_core::{Fit, Predict, PredictProba, Rng, datasets, metrics};

fn main() {
    let data = datasets::make_moons(400, 0.1, 42);
    let (train, test) = data.split(0.75);
    println!(
        "two moons: {} training and {} test records",
        train.nsamples(),
        test.nsamples()
    );

    // --- By hand -------------------------------------------------------------------
    let mut rng = Rng::new(0);
    let model = Sequential::new()
        .add(Linear::new(2, 32, &mut rng))
        .add(Relu)
        .add(Linear::new(32, 32, &mut rng))
        .add(Relu)
        .add(Linear::new(32, 2, &mut rng));
    let mut optimizer = Adam::new(model.parameters(), 0.01);
    println!("\nhand-written loop, {} parameters", model.num_parameters());

    let mut order: Vec<usize> = (0..train.nsamples()).collect();
    for epoch in 1..=100 {
        rng.shuffle(&mut order);
        let mut total = 0.0;
        for batch in order.chunks(32) {
            let x = Tensor::from_matrix(&train.records().select_rows(batch));
            let y: Vec<usize> = batch.iter().map(|&i| train.targets()[i]).collect();
            let loss = cross_entropy(&model.forward(&x), &y);
            optimizer.zero_grad();
            loss.backward();
            optimizer.step();
            total += loss.item() * batch.len() as f64;
        }
        if epoch % 20 == 0 {
            println!(
                "  epoch {epoch:3}: loss {:.4}",
                total / train.nsamples() as f64
            );
        }
    }
    let logits = no_grad(|| model.forward(&Tensor::from_matrix(test.records())));
    let predicted: Vec<usize> = logits
        .to_matrix()
        .iter_rows()
        .map(|row| usize::from(row[1] > row[0]))
        .collect();
    println!(
        "  test accuracy {:.1} %",
        100.0 * metrics::accuracy(test.targets(), &predicted)
    );

    // --- With MlpClassifier --------------------------------------------------------
    let classifier = MlpClassifier::params()
        .hidden(&[32, 32])
        .learning_rate(0.01)
        .epochs(200)
        .seed(0)
        .fit(&train)
        .expect("valid hyperparameters");
    let curve = classifier.loss_curve();
    println!("\nMlpClassifier stopped after {} epochs", curve.len());
    for (epoch, loss) in curve.iter().enumerate().step_by(10) {
        println!("  epoch {:3}: loss {loss:.4}", epoch + 1);
    }
    let accuracy = metrics::accuracy(test.targets(), &classifier.predict(test.records()));
    println!("  test accuracy {:.1} %", 100.0 * accuracy);
    let log_loss = metrics::log_loss(test.targets(), &classifier.predict_proba(test.records()));
    println!("  test log-loss {log_loss:.4}");
}
