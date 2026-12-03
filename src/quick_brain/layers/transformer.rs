use crate::quick_brain::Matrix;

pub struct Embed {}

pub struct Attention {
    pub query: Matrix,
    pub key: Matrix,
    pub value: Matrix,
}

pub struct Unembed {}
