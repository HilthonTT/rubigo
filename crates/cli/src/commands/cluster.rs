//! `rubigo cluster <DATA.csv>`: group the rows of a CSV file.

use rubigo::clustering::{AgglomerativeClustering, Dbscan, GaussianMixture, KMeans, Linkage};
use rubigo::csv::Csv;
use rubigo::preprocessing::{SimpleImputer, StandardScaler, Strategy};
use rubigo::{Dataset, Fit, Matrix, Predict, Transformer, metrics};

use super::AppResult;
use crate::args::Options;

pub fn run(opts: &Options) -> AppResult {
    opts.allow(&[
        "algorithm",
        "k",
        "eps",
        "min-points",
        "linkage",
        "target",
        "no-scale",
        "out",
        "seed",
    ])?;
    let [path] = opts.positional.as_slice() else {
        return Err(
            "usage: rubigo cluster <DATA.csv> [--algorithm kmeans|dbscan|gmm|agglomerative]".into(),
        );
    };
    let csv = Csv::read(path)?.allow_missing(true);
    // With --target, that column is left out of the features and used to score the result.
    let (records, truth, names) = match opts.get_opt::<String>("target")? {
        Some(t) => {
            let d = csv.classification(Some(&t))?;
            let names = d.feature_names();
            let (x, y) = d.into_parts();
            (x, Some(y), names)
        }
        None => {
            let d = csv.unlabeled()?;
            let names = d.feature_names();
            (d.into_parts().0, None, names)
        }
    };
    // `records` keeps its gaps, so that --out writes the rows as they were.
    let missing = super::fit::count_missing(&records);
    let filled = if missing > 0 {
        println!("{missing} missing values, filled with the column medians");
        SimpleImputer::params()
            .strategy(Strategy::Median)
            .fit(&Dataset::from(records.clone()))?
            .transform(&records)
    } else {
        records.clone()
    };
    let x = if opts.flag("no-scale") {
        filled
    } else {
        StandardScaler::params()
            .fit(&Dataset::from(filled.clone()))?
            .transform(&filled)
    };
    let data = Dataset::from(x.clone());
    let k: usize = opts.get("k", 3)?;
    let seed: u64 = opts.get("seed", 42)?;
    let algorithm = opts.string("algorithm", "kmeans");

    let labels: Vec<Option<usize>> = match algorithm.as_str() {
        "kmeans" | "k-means" => {
            let model = KMeans::params().n_clusters(k).seed(seed).fit(&data)?;
            println!(
                "k-means: inertia {:.3} after {} iterations",
                model.inertia(),
                model.n_iter()
            );
            model.labels().iter().map(|&l| Some(l)).collect()
        }
        "gmm" | "gaussian-mixture" => {
            let model = GaussianMixture::params()
                .n_components(k)
                .seed(seed)
                .fit(&data)?;
            println!(
                "Gaussian mixture: mean log-likelihood {:.3}, BIC {:.1}, converged: {}",
                model.lower_bound(),
                model.bic(&x),
                model.converged()
            );
            model.predict(&x).into_iter().map(Some).collect()
        }
        "dbscan" => {
            let model = Dbscan::params()
                .eps(opts.get("eps", 0.5)?)
                .min_points(opts.get("min-points", 5)?)
                .fit(&data)?;
            println!(
                "DBSCAN: {} clusters, {} noise points",
                model.n_clusters(),
                model.n_noise()
            );
            model.labels().to_vec()
        }
        "agglomerative" | "hierarchical" => {
            let linkage = match opts.string("linkage", "ward").as_str() {
                "ward" => Linkage::Ward,
                "single" => Linkage::Single,
                "complete" => Linkage::Complete,
                "average" => Linkage::Average,
                other => {
                    return Err(format!(
                        "unknown linkage `{other}` (ward, single, complete, average)"
                    )
                    .into());
                }
            };
            let model = AgglomerativeClustering::params()
                .n_clusters(k)
                .linkage(linkage)
                .fit(&data)?;
            println!("agglomerative ({linkage:?} linkage)");
            model.labels().iter().map(|&l| Some(l)).collect()
        }
        other => {
            return Err(format!(
                "unknown algorithm `{other}` (kmeans, dbscan, gmm, agglomerative)"
            )
            .into());
        }
    };

    print_summary(&x, &labels, truth.as_deref());
    if let Some(out) = opts.get_opt::<String>("out")? {
        write_labels(&out, &records, &names, &labels)?;
        println!("\nWrote {out}");
    }
    Ok(())
}

fn print_summary(x: &Matrix, labels: &[Option<usize>], truth: Option<&[usize]>) {
    let clusters = labels.iter().flatten().max().map_or(0, |m| m + 1);
    println!("\n{:<10}{:>8}", "cluster", "rows");
    for c in 0..clusters {
        let n = labels.iter().filter(|l| **l == Some(c)).count();
        println!("{c:<10}{n:>8}");
    }
    let noise = labels.iter().filter(|l| l.is_none()).count();
    if noise > 0 {
        println!("{:<10}{noise:>8}", "noise");
    }
    println!(
        "\nsilhouette score: {:.3}",
        metrics::silhouette_score(x, labels)
    );
    if let Some(truth) = truth {
        // Noise becomes its own label for the comparison.
        let predicted: Vec<usize> = labels.iter().map(|l| l.unwrap_or(clusters)).collect();
        println!(
            "adjusted Rand index vs --target: {:.3}",
            metrics::adjusted_rand_index(truth, &predicted)
        );
        println!(
            "normalised mutual information: {:.3}",
            metrics::normalized_mutual_information(truth, &predicted)
        );
    }
}

fn write_labels(
    path: &str,
    records: &Matrix,
    names: &[String],
    labels: &[Option<usize>],
) -> AppResult {
    let mut header = names.to_vec();
    header.push("cluster".into());
    let cells: Vec<String> = labels
        .iter()
        .map(|l| l.map_or("noise".into(), |c| c.to_string()))
        .collect();
    std::fs::write(
        path,
        rubigo::csv::to_csv_string(records, &header, Some(&cells)),
    )?;
    Ok(())
}
