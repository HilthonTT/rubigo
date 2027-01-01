mod args;
mod commands;

use std::process::ExitCode;

use args::Options;

const USAGE: &str = "\
rubigo — machine learning in pure Rust, with zero dependencies

USAGE:
    rubigo <COMMAND> [OPTIONS]

COMMANDS:
    fit <DATA.csv>      Cross-validate models on a CSV file and rank them
    cluster <DATA.csv>  Cluster the rows of a CSV file
    demo                Run every model on built-in synthetic datasets
    models              List the models `fit` and `demo` can use
    vision <COMMAND>    Train and run the CNN that recognises animals in photos
                        (`rubigo vision --help` for its commands)

FIT OPTIONS:
    --target <COLUMN>   Column to predict: name or 0-based index [default: last]
    --task <TASK>       auto | classification | regression     [default: auto: text or
                        at most 20 distinct whole numbers means classification]
    --model <NAMES>     Comma-separated model names, or all    [default: all]
    --folds <K>         Cross-validation folds                 [default: 5]
    --seed <N>          Seed for shuffling and the models      [default: 42]

CLUSTER OPTIONS:
    --algorithm <NAME>  kmeans | dbscan | gmm | agglomerative  [default: kmeans]
    --k <N>             Clusters (kmeans, gmm, agglomerative)  [default: 3]
    --eps <R>           DBSCAN neighbourhood radius            [default: 0.5]
    --min-points <N>    DBSCAN points for a dense region       [default: 5]
    --linkage <NAME>    ward | single | complete | average     [default: ward]
    --target <COLUMN>   Leave this column out and compare the clusters with it
    --no-scale          Do not standardise the features first
    --out <FILE>        Write the rows with a `cluster` column as CSV
    --seed <N>                                                 [default: 42]

DEMO OPTIONS:
    --model <NAMES>     Only these models                      [default: all]
    --samples <N>       Rows per synthetic dataset             [default: 400]
    --folds <K>, --seed <N>

The CSV reader detects the delimiter (, ; or tab) and a header row. Missing features
(empty, NA, N/A, NaN, null, none or ?) are filled with the column median. Every model
runs behind a standard scaler fitted on the training folds.
";

const VISION_USAGE: &str = "\
rubigo vision — a convolutional network that recognises animals in photos

USAGE:
    rubigo vision <COMMAND> [OPTIONS]

COMMANDS:
    train             Train a new model on the CIFAR-10 animal images
    evaluate          Measure accuracy on the test set and print a confusion matrix
    predict <IMAGE>…  Classify your own .jpg, .png, .ppm or .bmp images
    expand            Write a bigger training set of flipped, shifted and rotated copies
    export-samples    Save some test images as .png files to try `predict` on
    info              Show the network architecture

SHARED OPTIONS:
    --dataset <NAME>  animals | cifar10 | cifar100 [default: animals; evaluate
                      picks it from the model's classes]   (all but predict, info)
    --data <DIR>      Dataset folder           [default: data/cifar-10-batches-bin,
                      or data/cifar-100-binary for cifar100] (all but predict, info)
    --model <PATHS>   Model file, folder of models, or comma-separated list. Several
                      models form an ensemble that averages their predictions.
                      [default: models/animals.bin]  (train, evaluate, predict, info)
    --threads <N>     Worker threads           [default: all cores] (train, evaluate)

TRAIN OPTIONS:
    --epochs <N>            [default: 20]
    --batch-size <N>        [default: 64]
    --lr <RATE>             Initial learning rate               [default: 0.001]
    --schedule <SPEC>       constant | exp:<decay> | step:<factor>:<every> | time:<decay>
                            | cosine[:<min factor>]             [default: exp:0.9]
    --warmup <EPOCHS>       Ramp the learning rate up linearly  [default: 0]
    --optimizer <NAME>      adam | adamw | sgd | rmsprop        [default: adam]
    --weight-decay <W>      Decoupled weight decay for adamw    [default: 0.01]
    --loss <NAME>           cross-entropy | mse                 [default: cross-entropy]
    --l2 <LAMBDA>           L2 regularisation (weight decay)    [default: 0]
    --clip <NORM>           Gradient clipping by global norm    [default: off]
    --activation <NAME>     relu | leaky-relu | elu | sigmoid | tanh | softplus [default: relu]
    --init <NAME>           he | xavier | uniform | zero        [default: he]
    --dropout <RATE>        Dropout before the output layer     [default: 0.25]
    --width <N>             Filters in the first conv layer     [default: 16]
    --batch-norm            Batch normalisation after every conv and hidden layer
    --residual              Add a residual block (two convs + shortcut) to each stage
    --pool <NAME>           max | avg | stride                  [default: max]
    --global-pool           Global average pooling instead of the 128-unit hidden layer
    --seed <N>              Random seed for reproducible runs
    --limit <N>             Only use the first N training images (quick experiments)
    --no-augment            Disable all random augmentation during training
    --jitter <STRENGTH>     Random brightness/contrast/saturation, e.g. 0.2 [default: 0]
    --cutout <PIXELS>       Blank a random square of this size  [default: 0]
    --mixup <ALPHA>         Blend image pairs and their labels, e.g. 0.2 [default: 0]
    --resume                Continue training the model at --model
    --val <FRACTION>        Hold out this share of the training images to choose
                            the best epoch (0 = choose by test accuracy) [default: 0.1]
    --log <FILE>            Write per-epoch loss and accuracy as CSV
    --patience <N>          Stop after N epochs without a new best model [default: off]

EVALUATE / PREDICT OPTIONS:
    --tta                   Test-time augmentation: also classify the mirror image
    --fit <MODE>            predict only: crop | pad | stretch  [default: crop]
    --auto-contrast         predict only: stretch the brightness range first
    --explain <OUT>         predict only: save a heat map of the pixels that drove the
                            top class. OUT is a .png or .ppm file for one image, or a
                            folder that receives <image>-heatmap.png files for several
    --top <N>               predict only: how many classes to list  [default: 10]
    --json                  predict only: print the results as JSON

EXPAND OPTIONS:
    --out <DIR>             [default: data/cifar-10-expanded or data/cifar-100-expanded]
    --shift <PIXELS>        Shifted copy (0 = none)             [default: 2]
    --rotate <DEGREES>      Rotated copy (0 = none)             [default: 12]
    --no-flip               No mirrored copy

EXPORT-SAMPLES OPTIONS:
    --out <DIR>             [default: samples]
    --count <N>             [default: 12]
    --scale <N>             Upscale factor for easier viewing   [default: 4]
    --format <NAME>         png | ppm                           [default: png]

Get the dataset first with scripts/download_data.sh (Linux/macOS) or
scripts\\download_data.ps1 (Windows); add `cifar100` for CIFAR-100.
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn is_help(arg: &str) -> bool {
    matches!(arg, "help" | "-h" | "--help")
}

fn run(args: &[String]) -> commands::AppResult {
    let Some((command, rest)) = args.split_first() else {
        print!("{USAGE}");
        return Ok(());
    };
    match command.as_str() {
        "vision" => run_vision(rest),
        "fit" | "cluster" | "demo" | "models" => {
            let opts = Options::parse(rest)?;
            if opts.flag("help") {
                print!("{USAGE}");
                return Ok(());
            }
            match command.as_str() {
                "fit" => commands::fit::run(&opts),
                "cluster" => commands::cluster::run(&opts),
                "demo" => commands::demo::run(&opts),
                _ => commands::fit::list_models(&opts),
            }
        }
        c if is_help(c) => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command `{other}` (run `rubigo help`)").into()),
    }
}

fn run_vision(args: &[String]) -> commands::AppResult {
    let Some((command, rest)) = args.split_first() else {
        print!("{VISION_USAGE}");
        return Ok(());
    };
    const COMMANDS: &[&str] = &[
        "train",
        "evaluate",
        "eval",
        "predict",
        "expand",
        "export-samples",
        "info",
    ];
    if is_help(command) {
        print!("{VISION_USAGE}");
        return Ok(());
    }
    if !COMMANDS.contains(&command.as_str()) {
        return Err(
            format!("unknown vision command `{command}` (run `rubigo vision --help`)").into(),
        );
    }
    let opts = Options::parse(rest)?;
    if opts.flag("help") {
        print!("{VISION_USAGE}");
        return Ok(());
    }
    match command.as_str() {
        "train" => commands::train::run(&opts),
        "evaluate" | "eval" => commands::evaluate::run(&opts),
        "predict" => commands::predict::run(&opts),
        "expand" => commands::expand::run(&opts),
        "export-samples" => commands::export_samples::run(&opts),
        _ => commands::info::run(&opts),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_command_is_reported_before_option_errors() {
        let args: Vec<String> = ["vision", "trian", "--epochs"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let err = run(&args).unwrap_err().to_string();
        assert!(err.contains("unknown vision command `trian`"), "{err}");
    }
}
