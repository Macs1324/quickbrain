use crate::{
    quick_brain::{
        activation::Activation,
        layers::{Attention, Dense},
        sequential::Sequential,
        Layer, Matrix,
    },
    quick_grad::{grad_tape::GradTape, var::Var},
};

pub struct TransformerSize {
    pub vocab: usize,
    pub embedding: usize,
    pub context: usize,
    // By how many times the MLP stretches out the data before recompressing it (e.g. x4)
    pub mlp_expansion: usize,
}

pub struct Block {
    attention: Attention,
    mlp: Sequential,
}

impl Block {
    pub fn new(tape: &GradTape, size: TransformerSize) -> Block {
        Block {
            attention: Attention::new(tape, size.context, size.embedding),
            mlp: {
                let mut model = Sequential::new();
                model.add_layer(Dense::new(
                    tape,
                    size.embedding,
                    size.embedding * size.mlp_expansion,
                    Activation::ReLU,
                ));
                model.add_layer(Dense::new(
                    tape,
                    size.embedding * size.mlp_expansion,
                    size.embedding,
                    Activation::NoActivation,
                ));
                model
            },
        }
    }
}
