//! `rubigo fit <DATA.csv>`: cross-validate classic models on a CSV file.

use rubigo::csv::Csv;
use rubigo::{Dataset, Matrix, Rng};

use super::AppResult;
use super::models::{self, CLASSIFIERS, REGRESSORS};
use crate::args::Options;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Task {
    Classification,
    Regression,
}

pub fn run(opts: &Options) -> AppResult {
    opts.allow(&["target", "task", "model", "folds", "seed"])?;
    let [path] = opts.positional.as_slice() else {
        return Err("usage: rubigo fit <DATA.csv> [--target <COLUMN>] [--model <NAMES>]".into());
    };
    let csv = Csv::read(path)?.allow_missing(true);
    let target = opts.get_opt::<String>("target")?;
    let task = match opts.string("task", "auto").as_str() {
        "auto" => detect_task(&csv, target.as_deref()),
        "classification" | "classify" => Task::Classification,
        "regression" | "regress" => Task::Regression,
        other => {
            return Err(
                format!("unknown task `{other}` (auto, classification, regression)").into(),
            );
        }
    };
    let folds: usize = opts.get("folds", 5)?;
    let seed: u64 = opts.get("seed", 42)?;
    let spec = opts.string("model", "all");
    let mut rng = Rng::new(seed);

    match task {
        Task::Classification => {
            let data = csv.classification(target.as_deref())?.shuffle(&mut rng);
            let chosen = models::select(CLASSIFIERS, &spec)?;
            models::check_folds(folds, data.nsamples())?;
            let names: Vec<String> = (0..data.n_classes()).map(|c| data.class_name(c)).collect();
            header(
                path,
                &data,
                &format!("{} classes ({})", data.n_classes(), names.join(", ")),
                folds,
            );
            report(
                models::compare(&chosen, &data, folds, seed),
                "accuracy",
                true,
            );
        }
        Task::Regression => {
            let data = csv.regression(target.as_deref())?.shuffle(&mut rng);
            let chosen = models::select(REGRESSORS, &spec)?;
            models::check_folds(folds, data.nsamples())?;
            let name = data.target_names().first().cloned().unwrap_or_default();
            header(path, &data, &format!("target `{name}`"), folds);
            report(models::compare(&chosen, &data, folds, seed), "R²", false);
        }
    }
    Ok(())
}

/// Classification when the target column is not numeric, or holds at most 20 distinct
/// whole numbers; regression otherwise.
fn detect_task(csv: &Csv, target: Option<&str>) -> Task {
    match csv.regression(target) {
        Err(_) => Task::Classification,
        Ok(data) => {
            let mut values: Vec<f64> = data.targets().to_vec();
            values.sort_by(f64::total_cmp);
            values.dedup();
            if values.len() <= 20 && values.iter().all(|v| v.fract() == 0.0) {
                Task::Classification
            } else {
                Task::Regression
            }
        }
    }
}

fn header<T>(path: &str, data: &Dataset<T>, what: &str, folds: usize) {
    println!(
        "{path}: {} rows, {} features, {what}\n{folds}-fold cross-validation, features standardised per fold\n",
        data.nsamples(),
        data.nfeatures()
    );
    let missing = count_missing(data.records());
    if missing > 0 {
        println!(
            "{missing} missing values, filled with the column medians of the training folds\n"
        );
    }
}

/// Number of missing (NaN) values.
pub fn count_missing(records: &Matrix) -> usize {
    records.as_slice().iter().filter(|v| v.is_nan()).count()
}

pub fn report(outcomes: Vec<models::Outcome>, metric: &str, percent: bool) {
    println!("{:<18}{:<22}{:>8}", "model", metric, "time");
    for o in outcomes {
        match o.result {
            Ok(cv) => println!(
                "{:<18}{:<22}{:>7.2}s",
                o.name,
                models::format_score(&cv, percent),
                o.seconds
            ),
            Err(e) => println!("{:<18}failed: {e}", o.name),
        }
    }
}

pub fn list_models(opts: &Options) -> AppResult {
    opts.allow(&[])?;
    opts.no_positional()?;
    println!("Classification (rubigo fit … --model <NAME>):");
    for m in CLASSIFIERS {
        println!("  {:<18}{}", m.name, m.description);
    }
    println!("\nRegression:");
    for m in REGRESSORS {
        println!("  {:<18}{}", m.name, m.description);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_the_task_from_the_target_column() {
        let labels = Csv::parse("a,b\n1,x\n2,y\n", b',', true).unwrap();
        assert_eq!(detect_task(&labels, None), Task::Classification);
        let classes = Csv::parse("a,b\n1,0\n2,1\n3,1\n", b',', true).unwrap();
        assert_eq!(detect_task(&classes, None), Task::Classification);
        let values = Csv::parse("a,b\n1,0.5\n2,1.25\n", b',', true).unwrap();
        assert_eq!(detect_task(&values, None), Task::Regression);
    }

    #[test]
    fn invalid_fold_counts_fail_the_command() {
        let path = std::env::temp_dir().join(format!("cli-folds-{}.csv", std::process::id()));
        std::fs::write(&path, "a,b,c\n1,2,0\n1.5,2.2,0\n5,6,1\n5.5,6.1,1\n").unwrap();
        let run_with = |folds: &str| {
            let args: Vec<String> = [path.to_str().unwrap(), "--model", "knn", "--folds", folds]
                .iter()
                .map(|s| s.to_string())
                .collect();
            run(&Options::parse(&args).unwrap())
        };
        let (one, too_many, ok) = (run_with("1"), run_with("5"), run_with("2"));
        std::fs::remove_file(&path).unwrap();
        assert!(one.unwrap_err().to_string().contains("--folds"));
        assert!(too_many.is_err());
        assert!(ok.is_ok());
    }

    #[test]
    fn a_gap_in_a_feature_does_not_change_the_task() {
        let csv = Csv::parse("a,b\n,0.5\n2,1.25\n", b',', true).unwrap();
        assert_eq!(
            detect_task(&csv.allow_missing(true), None),
            Task::Regression
        );
    }
}
