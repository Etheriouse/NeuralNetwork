use core::fmt;

use faer::{Mat, Scale, unzip, zip};
use rand::seq::SliceRandom;

use crate::{
    display::fmt_matrix,
    func::{ActiFn, D_RE_LU, D_SIGMOID, D_TANH, HE_INIT, RE_LU, SIGMOID, TANH, XAVIER_INIT},
};

#[derive(Debug)]
pub struct Layer {
    pub weight: Mat<f32>,
    b: Mat<f32>,
    f: ActiFn,
    pub(crate) tf: Activation,
}

impl Layer {
    /**
     * Row of matrix is neural
     * colomn of matrix is weigth
     */
    pub fn new(neurals: usize, entrys: usize, f: ActiFn, tf: Activation) -> Self {
        // randomize value inside here
        Self {
            weight: match tf {
                Activation::ReLU => HE_INIT,
                Activation::Sigmoid => XAVIER_INIT,
                Activation::Tanh => XAVIER_INIT,
            }(neurals, entrys),
            b: Mat::<f32>::zeros(neurals, 1),
            // weight: Mat::<f32>::zeros(neurals, entrys),
            // b: Mat::<f32>::zeros(neurals, 1),
            f,
            tf,
        }
    }

    pub fn calcule(&self, entrys: &Mat<f32>) -> (Mat<f32>, Mat<f32>) {
        let wa = &self.weight * entrys;
        let z = &wa + &self.b;

        //self.matrix.mul_assign(rhs);

        // do f(matrix+b) and return
        let a = (self.f)(z.clone());
        return (z, a);
    }

    // test function

    pub fn get_w(&self, neural: usize, weight: usize) -> f32 {
        self.weight[(neural, weight)]
    }

    pub fn set_w(&mut self, neural: usize, weight: usize, value: f32) {
        self.weight[(neural, weight)] = value;
    }

    pub fn get_b(&self, neural: usize) -> f32 {
        self.b[(neural, 0)]
    }

    pub fn set_b(&mut self, neural: usize, value: f32) {
        self.b[(neural, 0)] = value;
    }
}

#[derive(Debug)]
pub struct Network {
    pub layers: Vec<Layer>,
    a: Vec<Mat<f32>>,
    z: Vec<Mat<f32>>,
    grad_w: Vec<Mat<f32>>,
    grad_b: Vec<Mat<f32>>,
}

#[derive(Debug)]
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
                f,
            ));

            weight = neural;
        }

        Self {
            layers,
            z: vec![],
            a: vec![],
            grad_w: vec![],
            grad_b: vec![],
        }
    }

    pub fn think(&self, entrys: &Mat<f32>) -> Mat<f32> {
        let mut previous = entrys.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            let (z, a) = layer.calcule(&previous);
            // println!("Layer {}:", i + 1);
            // println!("  z = {z:?}");
            // println!("  a = {a:?}");
            previous = a;
        }
        return previous;
    }

    pub fn learning(
        &mut self,
        eta: f32,
        iteration: usize,
        entrys: &Vec<Mat<f32>>,
        wait: &Vec<Mat<f32>>,
        mse_each: usize,
    ) {
        assert_eq!(entrys.len(), wait.len());

        let mut rng = rand::rng();
        let mut indexs: Vec<usize> = (0..entrys.len()).collect();

        for i in 0..iteration {
            indexs.shuffle(&mut rng);

            for &i in &indexs {
                let y = self.forward_propagation(&entrys[i]);
                self.back_propagation(y, &wait[i]);
                self.gradient_descent(eta);
            }

            if i % mse_each == 0 {
                println!(
                    "Iteration {i} | MSE = {:.6}",
                    self.dataset_mse(entrys, wait)
                );
            }
        }
    }

    pub fn forward_propagation(&mut self, entrys: &Mat<f32>) -> Mat<f32> {
        self.z.clear();
        self.a.clear();
        self.a.push(entrys.clone());
        for layer in &mut self.layers {
            let previous = self.a.last().unwrap();
            let (z, a) = layer.calcule(previous);
            self.z.push(z);
            self.a.push(a);
        }
        self.a.last().unwrap().clone()
    }

    pub fn back_propagation(&mut self, y: Mat<f32>, y_hat: &Mat<f32>) {
        assert!(!self.z.is_empty(), "need to do forward_propagation before");
        self.grad_w.clear();
        self.grad_b.clear();

        let n = y.nrows() as f32;
        let nabla_given_l = ((y - y_hat) * Scale(2.0f32)) * Scale(1.0f32 / n);

        let mut delta_f = nabla_given_l;

        // this do nabla_given_l (*) f'(z_L);
        let z_f = self
            .z
            .last()
            .expect("forward_propagation had not be executed");
        let last_l = self.layers.last().expect("layer had not be > 0");

        zip!(&mut delta_f, z_f).for_each(|unzip!(d, z)| {
            *d *= match last_l.tf {
                Activation::ReLU => D_RE_LU(*z),
                Activation::Sigmoid => D_SIGMOID(*z),
                Activation::Tanh => D_TANH(*z),
            }
        });

        let mut delta_lp1 = delta_f;
        let mut delta_l;

        for l in (0..self.layers.len()).rev() {
            delta_l = delta_lp1.clone();

            // si pas last couche, on calcule le delta_l a partir de delta_lp1
            delta_l = if l == self.layers.len() - 1 {
                delta_lp1.clone()
            } else {
                self.layers[l + 1].weight.transpose() * &delta_lp1
            };

            if l < self.layers.len() - 1 {
                zip!(&mut delta_l, &mut self.z[l]).for_each(|unzip!(d, z)| {
                    *d *= match self.layers[l].tf {
                        Activation::ReLU => D_RE_LU(*z),
                        Activation::Sigmoid => D_SIGMOID(*z),
                        Activation::Tanh => D_TANH(*z),
                    }
                });
            }
            // sinon on garde le delta_l = delta_lp1 = delta_f

            // dL/dWl / gradient weight
            // l = layer of network, if l = 0, its first layer, so reel l is l+1 loop index for self.a uniqly
            self.grad_w.push(&delta_l * self.a[l].transpose());

            // dL/dWl / gradient bias
            self.grad_b.push(delta_l.clone());

            // end loop transfere lp1
            delta_lp1 = delta_l;
        }

        self.grad_b.reverse();
        self.grad_w.reverse();
        // reverse grad_w et grad_b pck stocker a l'enver
    }

    pub fn gradient_descent(&mut self, eta: f32) {
        for l in 0..self.layers.len() {
            self.layers[l].weight -= Scale(eta) * &self.grad_w[l];
            self.layers[l].b -= Scale(eta) * &self.grad_b[l];
        }
    }

    //mse = 1/n * Sigma (given[i]-wait[i])^2
    pub fn mean_squared_error(&self, given: &Mat<f32>, wait: &Mat<f32>) -> f32 {
        assert_eq!(given.nrows(), wait.nrows());
        assert_eq!(given.ncols(), wait.ncols());
        assert!(given.nrows() > 0 && given.ncols() > 0);

        let mut tmp = given - wait;
        tmp = tmp.map(|x| x * x);
        tmp.sum() / (tmp.ncols() as f32 * tmp.nrows() as f32)
    }

    pub fn dataset_mse(&self, x: &[Mat<f32>], y_hat: &[Mat<f32>]) -> f32 {
        let mut mse = 0.0;

        for (x, expected) in x.iter().zip(y_hat.iter()) {
            let prediction = self.think(x);

            mse += self.mean_squared_error(&prediction, expected);
        }

        mse /= x.len() as f32;
        mse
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

impl fmt::Display for Layer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "  Activation : {:?}", self.tf)?;
        writeln!(
            f,
            "  Dimensions : {} -> {}",
            self.weight.ncols(),
            self.weight.nrows()
        )?;

        for i in 0..self.weight.nrows() {
            write!(f, "\n  Neurone {} :\n", i + 1)?;

            write!(f, "    Weights : [")?;

            for j in 0..self.weight.ncols() {
                if j > 0 {
                    write!(f, ", ")?;
                }

                write!(f, "{:.3}", self.weight[(i, j)])?;
            }

            writeln!(f, "]")?;
            writeln!(f, "    Bias    : {:.3}", self.b[(i, 0)])?;
        }

        Ok(())
    }
}

impl fmt::Display for Network {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Layers : {}", self.layers.len())?;

        for (i, layer) in self.layers.iter().enumerate() {
            writeln!(f)?;
            writeln!(f, "┌── Layer {} ───────────────────", i + 1)?;
            write!(f, "{layer}")?;
            writeln!(f, "└──────────────────────────────")?;
        }

        Ok(())
    }
}

impl Network {
    pub fn summary(&self) {
        println!("Neural Network");
        println!("────────────────────────────");

        let mut total_params = 0;

        for (i, layer) in self.layers.iter().enumerate() {
            let inputs = layer.weight.ncols();
            let neurons = layer.weight.nrows();

            let params =
                layer.weight.nrows() * layer.weight.ncols() + layer.b.nrows() * layer.b.ncols();

            total_params += params;

            println!(
                "Layer {} | {} -> {} | {:?} | {} params",
                i + 1,
                inputs,
                neurons,
                layer.tf,
                params
            );
        }

        println!("────────────────────────────");
        println!("Total parameters : {total_params}");
    }
}
