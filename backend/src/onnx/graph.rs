use super::proto::{self, Attribute as A, FLOAT, HALF, I64};
use crate::{
    checkpoint::Weights,
    model::{Config, frozen::Frozen},
};
use anyhow::Result;
use std::{cell::RefCell, collections::HashMap};
use tch::{Device, Kind, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct V(usize);
pub const EMPTY: V = V(0);
type ConstantKey = (i32, Vec<i64>, Vec<u8>);

pub struct Graph {
    pub config: Config,
    pub half: bool,
    weights: RefCell<Frozen>,
    graph: RefCell<proto::Graph>,
    symbols: RefCell<Vec<String>>,
    constants: RefCell<HashMap<ConstantKey, V>>,
}

impl Graph {
    pub fn new(config: Config, weights: Weights, half: bool) -> Self {
        Self {
            config,
            half,
            weights: RefCell::new(Frozen {
                device: Device::Cpu,
                values: weights,
            }),
            graph: RefCell::new(proto::Graph {
                name: "Applio".to_string(),
                ..Default::default()
            }),
            symbols: RefCell::new(vec![String::new()]),
            constants: RefCell::default(),
        }
    }
    fn symbol(&self, name: String) -> V {
        let mut names = self.symbols.borrow_mut();
        let id = V(names.len());
        names.push(name);
        id
    }
    fn name(&self, x: V) -> String {
        self.symbols.borrow()[x.0].clone()
    }
    pub fn input(&self, name: &str, dtype: i32, shape: &[i64]) -> V {
        self.graph
            .borrow_mut()
            .input
            .push(proto::ValueInfo::new(name, dtype, shape));
        self.symbol(name.to_owned())
    }
    pub fn op(&self, op: &str, inputs: &[V], attrs: Vec<A>) -> V {
        let name = format!("{op}_{}", self.symbols.borrow().len());
        self.graph.borrow_mut().node.push(proto::Node {
            name: name.clone(),
            op_type: op.into(),
            input: inputs.iter().map(|&x| self.name(x)).collect(),
            output: vec![name.clone()],
            attribute: attrs,
        });
        self.symbol(name)
    }
    pub fn unary(&self, op: &str, x: V) -> V {
        self.op(op, &[x], vec![])
    }
    pub fn binary(&self, op: &str, x: V, y: V) -> V {
        self.op(op, &[x, y], vec![])
    }
    pub fn add(&self, x: V, y: V) -> V {
        self.binary("Add", x, y)
    }
    pub fn sub(&self, x: V, y: V) -> V {
        self.binary("Sub", x, y)
    }
    pub fn mul(&self, x: V, y: V) -> V {
        self.binary("Mul", x, y)
    }
    pub fn scale(&self, x: V, s: f32) -> V {
        self.mul(x, self.float(s))
    }
    pub fn matmul(&self, x: V, y: V) -> V {
        self.binary("MatMul", x, y)
    }
    pub fn transpose(&self, x: V, axes: &[i64]) -> V {
        self.op("Transpose", &[x], vec![A::ints("perm", axes)])
    }
    pub fn swap(&self, x: V) -> V {
        self.transpose(x, &[0, 2, 1])
    }
    pub fn gather(&self, x: V, indices: V, axis: i64) -> V {
        self.op("Gather", &[x, indices], vec![A::int("axis", axis)])
    }
    pub fn concat(&self, x: &[V], axis: i64) -> V {
        self.op("Concat", x, vec![A::int("axis", axis)])
    }
    pub fn unsqueeze(&self, x: V, axis: i64) -> V {
        self.binary("Unsqueeze", x, self.ints(&[axis]))
    }
    pub fn reshape(&self, x: V, shape: &[i64]) -> V {
        self.binary("Reshape", x, self.ints(shape))
    }
    pub fn crop(&self, x: V, axis: i64, from: V, to: V) -> V {
        self.op("Slice", &[x, from, to, self.ints(&[axis])], vec![])
    }
    pub fn slice(&self, x: V, axis: i64, from: i64, to: i64) -> V {
        self.crop(x, axis, self.ints(&[from]), self.ints(&[to]))
    }
    pub fn split(&self, x: V, width: i64) -> (V, V) {
        (
            self.slice(x, 1, 0, width),
            self.slice(x, 1, width, width * 2),
        )
    }
    pub fn pad(&self, x: V, pads: &[i64]) -> V {
        self.binary("Pad", x, self.ints(pads))
    }
    pub fn cast(&self, x: V, dtype: i32) -> V {
        self.op("Cast", &[x], vec![A::int("to", dtype.into())])
    }
    pub fn leaky(&self, x: V, slope: f32) -> V {
        self.op("LeakyRelu", &[x], vec![A::float("alpha", slope)])
    }
    pub fn resize(&self, x: V, stride: i64, linear: bool) -> V {
        let mut attrs = vec![
            A::string("mode", if linear { "linear" } else { "nearest" }),
            A::string(
                "coordinate_transformation_mode",
                if linear { "half_pixel" } else { "asymmetric" },
            ),
        ];
        if !linear {
            attrs.push(A::string("nearest_mode", "floor"));
        }
        self.op(
            "Resize",
            &[x, EMPTY, self.floats(&[1., 1., stride as f32])],
            attrs,
        )
    }
    fn constant(&self, dtype: i32, dims: Vec<i64>, data: Vec<u8>) -> V {
        let key = (dtype, dims, data);
        if let Some(&v) = self.constants.borrow().get(&key) {
            return v;
        }
        let v = self.init(dtype, key.1.clone(), key.2.clone());
        self.constants.borrow_mut().insert(key, v);
        v
    }
    fn init(&self, dtype: i32, dims: Vec<i64>, data: Vec<u8>) -> V {
        let name = format!("constant_{}", self.symbols.borrow().len());
        self.graph
            .borrow_mut()
            .initializer
            .push(proto::Initializer {
                dims,
                name: name.clone(),
                data_type: dtype,
                raw_data: data,
            });
        self.symbol(name)
    }
    pub fn float(&self, x: f32) -> V {
        self.constant(FLOAT, vec![], x.to_le_bytes().to_vec())
    }
    pub fn int(&self, x: i64) -> V {
        self.constant(I64, vec![], x.to_le_bytes().to_vec())
    }
    pub fn ints(&self, x: &[i64]) -> V {
        self.constant(
            I64,
            vec![x.len() as i64],
            x.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }
    pub fn floats(&self, x: &[f32]) -> V {
        self.constant(
            FLOAT,
            vec![x.len() as i64],
            x.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }
    pub fn tensor(&self, t: &Tensor, half: bool) -> Result<V> {
        let kind = if half { Kind::Half } else { Kind::Float };
        let t = t.to_device(Device::Cpu).to_kind(kind).contiguous();
        let mut bytes = vec![0; t.numel() * kind.elt_size_in_bytes()];
        t.f_copy_data_u8(&mut bytes, t.numel())?;
        Ok(self.init(if half { HALF } else { FLOAT }, t.size(), bytes))
    }
    pub fn param(&self, key: &str) -> Result<V> {
        let tensor = self.weights.borrow_mut().take(key)?;
        let value = self.tensor(&tensor, self.half)?;
        Ok(if self.half {
            self.cast(value, FLOAT)
        } else {
            value
        })
    }
    pub fn linear(&self, x: V, path: &str) -> Result<V> {
        let l = self.weights.borrow_mut().layer(path)?;
        let w = self.tensor(&l.weight.transpose(0, 1), self.half)?;
        let x = if self.half { self.cast(x, HALF) } else { x };
        let mut y = self.matmul(x, w);
        if let Some(b) = l.bias {
            y = self.add(y, self.tensor(&b, self.half)?);
        }
        Ok(if self.half { self.cast(y, FLOAT) } else { y })
    }
    pub fn norm(&self, x: V, path: &str) -> Result<V> {
        let gamma = self.param(&format!("{path}.gamma"))?;
        let beta = self.param(&format!("{path}.beta"))?;
        Ok(self.swap(self.op(
            "LayerNormalization",
            &[self.swap(x), gamma, beta],
            vec![A::int("axis", -1), A::float("epsilon", 1e-5)],
        )))
    }
    pub fn conv(&self, x: V, path: &str) -> Result<V> {
        self.filter(x, path, 1, 1, false)
    }
    pub fn filter(&self, x: V, path: &str, stride: i64, dilation: i64, up: bool) -> Result<V> {
        let layer = self.weights.borrow_mut().layer(path)?;
        let k = layer.weight.size()[2];
        let pad = if up && stride % 2 == 1 {
            stride / 2 + 1
        } else {
            (k - stride) * dilation / 2
        };
        let mut attrs = vec![
            A::ints("kernel_shape", &[k]),
            A::ints("strides", &[stride]),
            A::ints("dilations", &[dilation]),
            A::ints("pads", &[pad, pad]),
        ];
        if up {
            attrs.push(A::ints("output_padding", &[stride % 2]));
        }
        let mut inputs = vec![
            if self.half { self.cast(x, HALF) } else { x },
            self.tensor(&layer.weight, self.half)?,
        ];
        if let Some(b) = layer.bias {
            inputs.push(self.tensor(&b, self.half)?);
        }
        let y = self.op(if up { "ConvTranspose" } else { "Conv" }, &inputs, attrs);
        Ok(if self.half { self.cast(y, FLOAT) } else { y })
    }
    pub fn finish(self, y: V, dtype: i32, meta: &serde_json::Value) -> proto::Model {
        let audio = self.name(y);
        let mut graph = self.graph.into_inner();
        graph.node.push(proto::Node {
            name: "output".to_owned(),
            input: vec![audio],
            output: vec!["audio".into()],
            op_type: "Identity".into(),
            ..Default::default()
        });
        graph.output.push(proto::ValueInfo::new(
            "audio",
            dtype,
            &[proto::BATCH, 1, proto::SAMPLES],
        ));
        proto::Model {
            ir_version: 8,
            producer_name: "Applio".to_owned(),
            producer_version: env!("CARGO_PKG_VERSION").to_string(),
            graph: Some(graph),
            opset_import: vec![proto::Opset { version: 17 }],
            metadata_props: vec![proto::Property {
                key: "model_info".to_string(),
                value: meta.to_string(),
            }],
        }
    }
}
