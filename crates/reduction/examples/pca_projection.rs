//! Compresses 10-dimensional blobs with PCA and with a random projection.
//!
//! Run with `cargo run -p rubigo-reduction --example pca_projection`.

use rubigo_core::datasets::make_blobs;
use rubigo_core::prelude::*;
use rubigo_reduction::{NComponents, Pca, Projection, RandomProjection};

fn main() -> Result<()> {
    let data = make_blobs(600, 3, 10, 1.5, 42);

    let pca = Pca::params()
        .n_components(NComponents::Variance(0.95))
        .fit(&data)?;
    println!(
        "PCA keeps {} of {} components for 95 % of the variance",
        pca.n_components(),
        pca.n_features()
    );
    for (i, ratio) in pca.explained_variance_ratio().iter().enumerate() {
        println!("  component {i}: {:5.1} %", 100.0 * ratio);
    }
    let restored = pca.inverse_transform(&pca.transform(data.records()));
    let error = restored.sub(data.records()).frobenius_norm() / data.records().frobenius_norm();
    println!("relative reconstruction error: {:.4}", error);

    let projection = RandomProjection::params()
        .projection(Projection::Sparse { density: None })
        .n_components(4)
        .seed(7)
        .fit(&data)?;
    let projected = projection.transform(data.records());
    println!(
        "random projection: {:?} -> {:?} (density {:.2})",
        data.records().shape(),
        projected.shape(),
        projection.density()
    );
    Ok(())
}
