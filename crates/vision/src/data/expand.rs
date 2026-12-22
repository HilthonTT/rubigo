use super::augment::{flip_horizontal, rotate, translate};
use super::{Dataset, IMAGE_SIZE};
use crate::error::{Error, Result};
use crate::nn::Rng;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpandOptions {
    pub flip: bool,
    pub shift: i32,
    pub rotate: f32,
}

impl Default for ExpandOptions {
    fn default() -> Self {
        Self {
            flip: true,
            shift: 2,
            rotate: 12.0,
        }
    }
}

impl ExpandOptions {
    /// Checks that the shift leaves some of the image in view and the angle is a number.
    pub fn check(&self) -> Result<()> {
        if self.shift.unsigned_abs() as usize >= IMAGE_SIZE {
            return Err(Error::invalid_parameter(format!(
                "shift must be smaller than the image size ({IMAGE_SIZE}), got {}",
                self.shift
            )));
        }
        if !self.rotate.is_finite() {
            return Err(Error::invalid_parameter(format!(
                "rotation must be a finite angle, got {}",
                self.rotate
            )));
        }
        Ok(())
    }

    pub fn factor(&self) -> usize {
        1 + usize::from(self.flip) + usize::from(self.shift != 0) + usize::from(self.rotate != 0.0)
    }
}

pub fn expand(dataset: &Dataset, options: &ExpandOptions, rng: &mut Rng) -> Dataset {
    let mut out = Dataset::new(dataset.class_names.clone());
    for i in 0..dataset.len() {
        let (image, label) = (dataset.image(i), dataset.labels[i]);
        out.push(image, label);
        if options.flip {
            out.push(&flip_horizontal(image), label);
        }
        if options.shift != 0 {
            let s = options.shift;
            let (dx, dy) = [(s, 0), (-s, 0), (0, s), (0, -s)][rng.below(4)];
            out.push(&translate(image, dx, dy), label);
        }
        if options.rotate != 0.0 {
            let angle = (rng.next_f32() * 2.0 - 1.0) * options.rotate;
            out.push(&rotate(image, angle), label);
        }
    }
    out.shuffled(rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::IMAGE_LEN;

    #[test]
    fn multiplies_every_class_by_the_factor() {
        let mut ds = Dataset::new(vec!["a".into(), "b".into()]);
        ds.push(&[10; IMAGE_LEN], 0);
        ds.push(&[20; IMAGE_LEN], 1);
        ds.push(&[30; IMAGE_LEN], 1);
        let options = ExpandOptions::default();
        let expanded = expand(&ds, &options, &mut Rng::new(1));
        assert_eq!(options.factor(), 4);
        assert_eq!(expanded.class_counts(), vec![4, 8]);

        let none = ExpandOptions {
            flip: false,
            shift: 0,
            rotate: 0.0,
        };
        assert_eq!(expand(&ds, &none, &mut Rng::new(1)).len(), 3);
    }

    #[test]
    fn checks_the_shift_and_the_angle() {
        let options = |shift, rotate| ExpandOptions {
            flip: false,
            shift,
            rotate,
        };
        assert!(ExpandOptions::default().check().is_ok());
        assert!(options(-31, -90.0).check().is_ok());
        assert!(options(32, 0.0).check().is_err());
        assert!(options(i32::MIN, 0.0).check().is_err());
        assert!(options(0, f32::NAN).check().is_err());
    }
}
