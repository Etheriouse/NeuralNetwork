use crate::neural::{Activation, Layer, Network};
mod neural;

/**
 * Todo =>
 * 
 * randomize when create layer
 * backpropagation ( use mse to do it)
 * gradient descending
 */

fn main() {
    println!("Hello, world!");

    let mut network = Network::new(3, vec![(2, Activation::ReLU), (1, Activation::Tanh)]);

    let mut entrys = Layer::new(3, 1, |mat| mat);
    entrys.set_w(0, 0, 1.0f32);
    entrys.set_w(1, 0, 2.0f32);
    entrys.set_w(2, 0, 3.0f32);

    network.layers[0].set_w(0, 0, 0.5);
    network.layers[0].set_w(0, 1, 1.5);
    network.layers[0].set_w(0, 2, 0.3);
    network.layers[0].set_w(1, 0, 0.1);
    network.layers[0].set_w(1, 1, 1.2);
    network.layers[0].set_w(1, 2, 0.7);

    network.layers[0].set_b(0, 1.2f32);
    network.layers[0].set_b(1, 0.8f32);

    network.layers[1].set_w(0, 0, 0.4);
    network.layers[1].set_w(0, 1, 0.2);
    network.layers[1].set_b(0, 1.1);

    let res = network.calcule(entrys.matrix);

    println!("{:?}", res);
}
