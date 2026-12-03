//! Cleans and expands a small table with missing values and a categorical column.
//!
//! Run with `cargo run -p rubigo-preprocessing --example preprocess`.

use rubigo_core::prelude::*;
use rubigo_preprocessing::{
    LabelEncoder, OneHotEncoder, PolynomialFeatures, SimpleImputer, StandardScaler, Strategy,
};

fn main() -> Result<()> {
    // Columns: age, income (k€), city code (0 = Lille, 1 = Lyon, 2 = Nantes). NaN = missing.
    let names = ["age", "income", "city"];
    let x = Matrix::from_rows(&[
        [25.0, 32.0, 0.0],
        [f64::NAN, 45.0, 1.0],
        [47.0, f64::NAN, 2.0],
        [52.0, 61.0, 1.0],
        [31.0, 38.0, 0.0],
    ]);
    let labels = ["no", "yes", "yes", "yes", "no"];
    let encoder = LabelEncoder::fit(&labels)?;
    let data = Dataset::new(x, encoder.transform(&labels)?)
        .with_feature_names(names)
        .with_target_names(encoder.classes());

    // Impute, then one-hot encode the city, then standardise everything.
    let steps = Pipeline::new(
        SimpleImputer::params().strategy(Strategy::Median),
        OneHotEncoder::params().columns([2]),
    )
    .then(StandardScaler::params())
    .fit(&data)?;
    let imputer = &steps.first.first;
    let one_hot = &steps.first.second;
    println!("imputed with medians: {:?}", imputer.statistics());
    println!("encoded columns: {:?}", one_hot.feature_names(&names));
    println!("standardised:\n{:.3}", steps.transform(data.records()));

    // Polynomial features need complete data: expand the imputed numeric columns.
    let numeric = imputer.transform(data.records()).select_columns(&[0, 1]);
    let poly = PolynomialFeatures::params()
        .include_bias(false)
        .fit(&Dataset::from(numeric.clone()))?;
    println!("degree-2 features: {:?}", poly.feature_names(&names[..2]));
    println!(
        "first record expanded: {:?}",
        poly.transform(&numeric).row(0)
    );
    Ok(())
}
