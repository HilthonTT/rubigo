//! The autograd basics: build `y = x·w + b`, back-propagate a loss, read the gradients,
//! and take a few gradient-descent steps by hand.
//!
//! ```sh
//! cargo run -p rubigo-autograd --example tensor_basics
//! ```

use rubigo_autograd::loss::mse;
use rubigo_autograd::{Tensor, no_grad};

fn main() {
    // Three records with two features, and the targets of y = 2·x₀ − x₁ + 0.5.
    let x = Tensor::new(vec![1.0, 2.0, 0.0, 1.0, 3.0, -1.0], &[3, 2]);
    let target = Tensor::new(vec![0.5, -0.5, 7.5], &[3, 1]);

    // Parameters are leaves that require gradients.
    let w = Tensor::param(vec![0.1, 0.1], &[2, 1]);
    let b = Tensor::param(vec![0.0], &[1]);

    let y = &x.matmul(&w) + &b; // [3, 2]·[2, 1] + [1] (broadcast) → [3, 1]
    let loss = mse(&y, &target);
    println!("x      = {x}");
    println!("w      = {w}");
    println!("b      = {b}");
    println!("y      = {y}");
    println!("loss   = {:.4}", loss.item());

    loss.backward();
    println!("∂L/∂w  = {:?}", w.grad().unwrap());
    println!("∂L/∂b  = {:?}", b.grad().unwrap());

    // Plain gradient descent, updating the parameters outside the graph.
    for step in 1..=500 {
        w.zero_grad();
        b.zero_grad();
        let loss = mse(&(&x.matmul(&w) + &b), &target);
        loss.backward();
        no_grad(|| {
            for p in [&w, &b] {
                let g = p.grad().unwrap();
                p.data_mut()
                    .iter_mut()
                    .zip(g)
                    .for_each(|(v, g)| *v -= 0.05 * g);
            }
        });
        if step % 100 == 0 {
            println!("step {step:3}: loss {:.6}", loss.item());
        }
    }
    println!("learned w = {:?} (true [2, -1])", w.to_vec());
    println!("learned b = {:?} (true [0.5])", b.to_vec());
}
