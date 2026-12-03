//! Support vector machines for [Rubigo](https://github.com/HilthonTT/rubigo).
//!
//! * [`Svc`]: kernel C-support-vector classification, trained with SMO and libsvm's
//!   second-order working-set selection; multiclass by one-vs-one voting
//! * [`Svr`]: kernel ε-support-vector regression with the same solver
//! * [`LinearSvc`]: linear SVM trained by dual coordinate descent (liblinear), with the
//!   hinge or squared hinge loss; multiclass by one-vs-rest. Much faster than [`Svc`] with
//!   [`Kernel::Linear`] on large data
//!
//! Kernels: [`Kernel::Linear`], [`Kernel::Rbf`], [`Kernel::Polynomial`] and
//! [`Kernel::Sigmoid`], with `γ` either fixed or derived from the data ([`Gamma`]).
//! SVMs are sensitive to the scale of the features: standardise them first, e.g. with
//! `rubigo-preprocessing`'s `StandardScaler` in a [`Pipeline`](rubigo_core::Pipeline).
//!
//! ```
//! use rubigo_core::datasets::make_circles;
//! use rubigo_core::metrics::accuracy;
//! use rubigo_core::prelude::*;
//! use rubigo_svm::{Kernel, Svc};
//!
//! // One class inside a ring of the other: no straight line separates them.
//! let data = make_circles(200, 0.5, 0.05, 1);
//! let model = Svc::params().c(10.0).kernel(Kernel::rbf(2.0)).fit(&data)?;
//!
//! let predicted = model.predict(data.records());
//! assert!(accuracy(data.targets(), &predicted) > 0.95);
//! println!("{} support vectors per class", model.n_support()[0]);
//! # Ok::<(), rubigo_core::Error>(())
//! ```

mod kernel;
mod linear;
mod smo;
mod svc;
mod svr;

pub use kernel::{Gamma, Kernel};
pub use linear::{LinearSvc, LinearSvcParams, Loss};
pub use svc::{Svc, SvcParams};
pub use svr::{Svr, SvrParams};

use rubigo_core::{Dataset, Error, Result, ensure};

/// Per-class multipliers of the penalty `C`, to make mistakes on some classes costlier
/// (e.g. on a rare class).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ClassWeight {
    /// Every class weighs 1.
    #[default]
    Uniform,
    /// `n_samples / (n_classes · count(class))`: rare classes weigh more.
    Balanced,
    /// Weight `w[c]` for class label `c`; needs an entry for every label present.
    Manual(Vec<f64>),
}

impl ClassWeight {
    fn check(&self) -> Result<()> {
        if let ClassWeight::Manual(weights) = self {
            ensure!(
                weights.iter().all(|w| w.is_finite() && *w > 0.0),
                "class weights must be finite and positive, got {weights:?}"
            );
        }
        Ok(())
    }

    /// The weight of each of `classes` (sorted labels) given the targets.
    fn resolve(&self, classes: &[usize], targets: &[usize]) -> Result<Vec<f64>> {
        match self {
            ClassWeight::Uniform => Ok(vec![1.0; classes.len()]),
            ClassWeight::Balanced => Ok(classes
                .iter()
                .map(|&c| {
                    let count = targets.iter().filter(|&&t| t == c).count();
                    targets.len() as f64 / (classes.len() * count) as f64
                })
                .collect()),
            ClassWeight::Manual(weights) => classes
                .iter()
                .map(|&c| {
                    weights.get(c).copied().ok_or_else(|| {
                        Error::invalid_parameter(format!(
                            "no class weight for class {c} ({} weights given)",
                            weights.len()
                        ))
                    })
                })
                .collect(),
        }
    }
}

/// Checks a classification dataset and returns its sorted distinct labels (at least two).
fn validate_classification(dataset: &Dataset<usize>) -> Result<Vec<usize>> {
    dataset.ensure_samples(2)?;
    if !dataset.records().is_finite() {
        return Err(Error::invalid_parameter(
            "the records contain NaN or infinite values",
        ));
    }
    let mut classes = dataset.targets().to_vec();
    classes.sort_unstable();
    classes.dedup();
    ensure!(
        classes.len() >= 2,
        "an SVM needs at least two classes, got only class {}",
        classes[0]
    );
    Ok(classes)
}

/// Checks the hyperparameters shared by every SVM.
fn check_common(c: f64, tol: f64, max_iter: usize) -> Result<()> {
    ensure!(
        c.is_finite() && c > 0.0,
        "C must be finite and positive, got {c}"
    );
    ensure!(
        tol.is_finite() && tol > 0.0,
        "tol must be finite and positive, got {tol}"
    );
    ensure!(max_iter > 0, "max_iter must be at least 1");
    Ok(())
}
