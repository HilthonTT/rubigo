//! Runs every clusterer on blobs and on two moons and compares them with the true
//! grouping (adjusted Rand index) and the silhouette score.
//!
//! ```sh
//! cargo run --release -p rubigo-clustering --example compare_clusterers
//! ```

use rubigo_clustering::{AgglomerativeClustering, Dbscan, GaussianMixture, KMeans, Linkage};
use rubigo_core::datasets::{make_blobs, make_moons};
use rubigo_core::metrics::{adjusted_rand_index, silhouette_score};
use rubigo_core::prelude::*;

fn report(name: &str, data: &Dataset<usize>, labels: &[Option<usize>]) {
    // Noise becomes its own group for the Rand index.
    let flat: Vec<usize> = labels.iter().map(|l| l.map_or(0, |c| c + 1)).collect();
    println!(
        "  {name:<26} ARI {:>6.3}   silhouette {:>6.3}",
        adjusted_rand_index(&flat, data.targets()),
        silhouette_score(data.records(), labels),
    );
}

fn some(labels: &[usize]) -> Vec<Option<usize>> {
    labels.iter().copied().map(Some).collect()
}

fn run(title: &str, data: &Dataset<usize>, k: usize, eps: f64) -> Result<()> {
    println!("{title} ({} records)", data.nsamples());

    let kmeans = KMeans::params().n_clusters(k).seed(42).fit(data)?;
    report("k-means", data, &some(kmeans.labels()));

    let gmm = GaussianMixture::params()
        .n_components(k)
        .n_init(3)
        .seed(42)
        .fit(data)?;
    report(
        "Gaussian mixture",
        data,
        &some(&gmm.predict(data.records())),
    );
    println!(
        "    (converged: {}, BIC {:.1})",
        gmm.converged(),
        gmm.bic(data.records())
    );

    let dbscan = Dbscan::params().eps(eps).min_points(5).fit(data)?;
    report("DBSCAN", data, dbscan.labels());
    println!(
        "    ({} clusters, {} noise records)",
        dbscan.n_clusters(),
        dbscan.n_noise()
    );

    for linkage in [Linkage::Ward, Linkage::Single] {
        let tree = AgglomerativeClustering::params()
            .n_clusters(k)
            .linkage(linkage)
            .fit(data)?;
        report(
            &format!("agglomerative ({linkage:?})"),
            data,
            &some(tree.labels()),
        );
    }
    println!();
    Ok(())
}

fn main() -> Result<()> {
    run("Gaussian blobs", &make_blobs(600, 4, 2, 0.8, 21), 4, 1.0)?;
    run("Two moons", &make_moons(400, 0.05, 7), 2, 0.2)?;
    Ok(())
}
