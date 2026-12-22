use std::fs;

use rubigo::vision::data::IMAGE_SIZE;
use rubigo::vision::data::cifar::{DatasetKind, Split};
use rubigo::vision::image::RgbImage;

use super::{AppResult, dataset};
use crate::args::Options;

pub fn run(opts: &Options) -> AppResult {
    opts.allow(&["data", "dataset", "out", "count", "scale", "format"])?;
    opts.no_positional()?;
    let (kind, data_dir) = dataset(opts, DatasetKind::Animals)?;
    let test_set = kind.load(&data_dir, Split::Test)?;
    let out_dir = opts.path("out", "samples");
    let count: usize = opts.get("count", 12)?;
    let scale: usize = opts.get("scale", 4)?;
    let format: String = opts.get("format", "png".to_string())?;
    if format != "png" && format != "ppm" {
        return Err(format!("--format must be png or ppm, not {format:?}").into());
    }
    if scale == 0 {
        return Err("--scale must be at least 1".into());
    }
    fs::create_dir_all(&out_dir)?;
    let count = count.min(test_set.len());
    for i in 0..count {
        let image = RgbImage::from_planar(IMAGE_SIZE, IMAGE_SIZE, test_set.image(i))
            .resize(IMAGE_SIZE * scale, IMAGE_SIZE * scale);
        let label = &test_set.class_names[test_set.labels[i] as usize];
        image.save(out_dir.join(format!("{i:04}_{label}.{format}")))?;
    }
    println!("Wrote {count} images to {}", out_dir.display());
    Ok(())
}
