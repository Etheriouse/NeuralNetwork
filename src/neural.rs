use std::f32::consts::E;

use faer::{
    traits::num_traits::{Pow, pow},
    *,
};

pub struct Layer {
    pub matrix: Mat<f32>,
    b: Mat<f32>,
    f: fn(Mat<f32>) -> Mat<f32>,
}

impl Layer {
    /**
     * Row of matrix is neural
     * colomn of matrix is weigth
     */
    pub fn new(neurals: usize, entrys: usize, f: fn(Mat<f32>) -> Mat<f32>) -> Self {
        // randomize value inside here
        Self {
            matrix: Mat::<f32>::zeros(neurals, entrys),
            b: Mat::<f32>::zeros(neurals, 1),
            f,
        }
    }

    pub fn calcule(&self, entrys: Mat<f32>) -> Mat<f32> {
        let sigma = &self.matrix * entrys;
        let z = &sigma + &self.b;

        //self.matrix.mul_assign(rhs);

        // do f(matrix+b) and return
        let a = (self.f)(z);
        a
    }

    // test function

    pub fn get_w(&self, neural: usize, weight: usize) -> f32 {
        self.matrix[(neural, weight)]
    }

    pub fn set_w(&mut self, neural: usize, weight: usize, value: f32) {
        self.matrix[(neural, weight)] = value;
    }

    pub fn get_b(&self, neural: usize) -> f32 {
        self.b[(neural, 0)]
    }

    pub fn set_b(&mut self, neural: usize, value: f32) {
        self.b[(neural, 0)] = value;
    }
}

/**
 * ReLU f(x) = max(0, x), keep value positive or nul
 * hidden layer
 */
const RE_LU: fn(f32) -> f32 = |x| x.max(0.0f32);
/**
 * Sigmoid f(x) = 1/(1+e^(-x)), transform to 0..1 number
 */
const SIGMOID: fn(f32) -> f32 = |x| 1.0f32 / (1.0f32 + (E).pow(-x));
/**
 * Tanh f(x) = tanh(x), produce a value to -1..1
 */
const TANH: fn(f32) -> f32 = |x| x.tanh();

pub struct Network {
    pub layers: Vec<Layer>,
}

pub enum Activation {
    ReLU,
    Sigmoid,
    Tanh,
}

impl Network {
    // later construct a network from a already training network saved in file

    pub fn new(entrys: usize, neurals: Vec<(usize, Activation)>) -> Self {
        let mut layers = Vec::new();
        let mut weight = entrys;
        for (neural, f) in neurals {
            layers.push(Layer::new(
                neural,
                weight,
                match f {
                    Activation::ReLU => |mat| mat.map(|x| RE_LU(*x)),
                    Activation::Sigmoid => |mat| mat.map(|x| SIGMOID(*x)),
                    Activation::Tanh => |mat| mat.map(|x| TANH(*x)),
                },
            ));

            weight = neural;
        }

        Self { layers }
    }

    pub fn calcule(&self, entrys: Mat<f32>) -> Mat<f32> {
        let mut previous = entrys;
        for layer in &self.layers {
            previous = layer.calcule(previous);
        }
        previous
    }

    pub fn mean_squared_error(&self, given: Mat<f32>, wait: Mat<f32>) -> f32 {
        let mut tmp = given - wait;
        tmp = tmp.map(|x| x * x);
        tmp.sum() / (tmp.ncols() as f32 * tmp.nrows() as f32)
    }
}

/*
    neural = vector of weight + activation func + bias (b)
    layer = vector of neural
    layer = matrice of weight

    for the matrice, each line equal one neural
    row = neural
    col = entry

    vector size b equal nb neural

    A = layer matrix
    v = entry vector
    b = bias vector
    r = A*v + b
    r is result vector, and apply activ func to each value of r to obtain result of layer

    L equal error^2 -> (given - wait)^2

backpropagation is calcule L(w) but l(w3) depend on l(w2) etc etc

    gradient = how to modify a weight
    -> derive L, so for one weight w and an entry x
    given = wx
    L(w) = (wx-wait)^2
    dL/dw = 4(wx-wait)
    if dL/dw neg, up weight else down weight
    if eq 0 do nothing

    gradient down is this
    to modify weight, n is the learning rate (between 0 and 1)
    w = w_ - n*(dL/dw)

    with multiple weight, a is the numero of weight
    L is vector of dL/dw(a)
    same for matrix
    so maj with one matrix calcul
    new_L_matrix = L - n* weigth_matrix

*/
