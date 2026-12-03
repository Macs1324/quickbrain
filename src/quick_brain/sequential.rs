use crate::{
    quick_brain::{Layer, Matrix},
    quick_grad::{grad_tape::GradTape, var::Var},
};

/// # Sequential
/// A sequential model
/// ## Example
/// ```
/// use quickbrain::quick_brain::layers::Dense;
/// use quickbrain::quick_brain::activation::Activation;
/// use quickbrain::quick_brain::sequential::Sequential;
/// use quickbrain::quick_grad::grad_tape::GradTape;
/// let t = GradTape::new();
/// let mut model = Sequential::new();
/// model.add_layer(Dense::new(&t, 2, 3, Activation::Sigmoid));
/// model.add_layer(Dense::new(&t, 3, 1, Activation::Sigmoid));
/// ```
pub struct Sequential {
    pub layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    /// # New
    /// Creates a new Sequential model
    /// ```
    /// use quickbrain::quick_brain::{sequential::Sequential, layers::Dense, activation::Activation};
    /// use quickbrain::quick_grad::grad_tape::GradTape;
    /// let mut t = GradTape::new();
    /// let mut model = Sequential::new();
    /// model.add_layer(Dense::new(&t, 2, 3, Activation::ReLU));
    /// model.add_layer(Dense::new(&t, 3, 1, Activation::Sigmoid));
    /// ```
    pub fn new() -> Sequential {
        Sequential { layers: vec![] }
    }

    /// # Add Layer
    /// Adds a layer to the model
    /// The layer must implement the Layer trait
    /// ```
    /// use quickbrain::quick_brain::layers::Dense;
    /// use quickbrain::quick_brain::activation::Activation;
    /// use quickbrain::quick_brain::sequential::Sequential;
    /// use quickbrain::quick_grad::grad_tape::GradTape;
    /// let t = GradTape::new();
    /// let mut model = Sequential::new();
    /// model.add_layer(Dense::new(&t, 2, 3, Activation::ReLU));
    /// ```
    pub fn add_layer<L: Layer + 'static>(&mut self, layer: L) {
        self.layers.push(Box::new(layer));
    }

    /// # Forward
    /// Runs the model on the input
    /// ```
    /// use quickbrain::quick_brain::layers::Dense;
    /// use quickbrain::quick_brain::activation::Activation;
    /// use quickbrain::quick_brain::sequential::Sequential;
    /// use quickbrain::quick_grad::grad_tape::GradTape;
    /// use quickbrain::quick_math::matrix::Matrix;
    ///
    /// let t = GradTape::new();
    /// let mut model = Sequential::new();
    /// model.add_layer(Dense::new(&t, 2, 3, Activation::ReLU));
    /// model.add_layer(Dense::new(&t, 3, 1, Activation::Sigmoid));
    /// let input = Matrix::g_from_array(&t, [[2.0, 1.0]]).transpose(&t);
    /// let output = model.forward(&t, &input);
    /// ```
    pub fn forward(&self, tape: &GradTape, input: &Matrix) -> Matrix {
        let mut r = input.clone();

        let len = self.layers.len();
        for i in 0..len {
            r = self.layers[i].forward(tape, &r);
        }

        r
    }

    /// # Get Input Shape
    /// Returns the input shape of the model
    /// ```
    /// use quickbrain::quick_brain::layers::Dense;
    /// use quickbrain::quick_brain::activation::Activation;
    /// use quickbrain::quick_brain::sequential::Sequential;
    /// use quickbrain::quick_grad::grad_tape::GradTape;
    /// let t = GradTape::new();
    /// let mut model = Sequential::new();
    /// model.add_layer(Dense::new(&t, 2, 3, Activation::ReLU));
    /// model.add_layer(Dense::new(&t, 3, 1, Activation::Sigmoid));
    /// let input_shape = model.get_input_shape(); // [2, 1]
    /// ```
    pub fn get_input_shape(&self) -> Vec<usize> {
        self.layers[0].get_input_shape()
    }

    /// # Get Output Shape
    /// Returns the output shape of the model
    /// ```
    /// use quickbrain::quick_brain::layers::Dense;
    /// use quickbrain::quick_brain::activation::Activation;
    /// use quickbrain::quick_brain::sequential::Sequential;
    /// use quickbrain::quick_grad::grad_tape::GradTape;
    /// let t = GradTape::new();
    /// let mut model = Sequential::new();
    /// model.add_layer(Dense::new(&t, 2, 3, Activation::ReLU));
    /// model.add_layer(Dense::new(&t, 3, 1, Activation::Sigmoid));
    /// let output_shape = model.get_output_shape(); // [1, 1]
    /// ```
    pub fn get_output_shape(&self) -> Vec<usize> {
        self.layers[self.layers.len() - 1].get_output_shape()
    }

    /// # Parameters
    /// Returns a vector of the parameters of the model
    /// ```
    /// use quickbrain::quick_brain::layers::Dense;
    /// use quickbrain::quick_brain::activation::Activation;
    /// use quickbrain::quick_brain::sequential::Sequential;
    /// use quickbrain::quick_grad::grad_tape::GradTape;
    ///
    /// let t = GradTape::new();
    /// let mut model = Sequential::new();
    /// model.add_layer(Dense::new(&t, 2, 3, Activation::ReLU));
    /// model.add_layer(Dense::new(&t, 3, 1, Activation::Sigmoid));
    /// let params = model.parameters();
    /// ```
    pub fn parameters(&mut self) -> Vec<&mut Var> {
        let mut params = vec![];
        for layer in self.layers.iter_mut() {
            for param in layer.parameters() {
                params.push(param);
            }
        }
        params
    }
}
