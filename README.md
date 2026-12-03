<p align="center">
  <img src="assets/logo.svg" width="128" alt="Rubigo logo">
</p>

<h1 align="center">Rubigo</h1>

<p align="center">
  A convolutional neural network that recognises animals in photos,<br>
  written from scratch in pure Rust with <b>zero dependencies</b>.
</p>

<p align="center">
  <a href="https://github.com/HilthonTT/rubigo/actions/workflows/ci.yml"><img src="https://github.com/HilthonTT/rubigo/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

🐦 bird · 🐱 cat · 🦌 deer · 🐶 dog · 🐸 frog · 🐴 horse — trained on the animal classes of
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). The best included model scores
**81%** on the 6 000 test images (random guessing: 16.7%).

## Quick start

```bash
git clone https://github.com/HilthonTT/rubigo.git
cd rubigo
cargo run --release -- vision predict my-photo.jpg --tta    # pre-trained model included
```

Photos can be JPEG, PNG, PPM or BMP; see [usage](docs/vision.md#using-your-own-photos).

To train your own model:

```bash
./scripts/download_data.sh
cargo run --release -- vision train
cargo run --release -- vision evaluate --tta
```

## Documentation

- [Usage](docs/vision.md): commands, your own photos, using it as a library
- [Training guide](docs/vision-training.md): every option, recipes, reference results
- [Architecture](docs/architecture.md): the crates, the network, how training works
- [Model format](docs/model-format.md) · [Dataset](data/README.md) · [Pre-trained models](models/README.md)
- [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

## License

[MIT](LICENSE). Originally called Pawnet; inspired by [m-jovanovic/digit-recognizer](https://github.com/m-jovanovic/digit-recognizer).
