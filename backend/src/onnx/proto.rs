//! ONNX IR v8 wire types used by the exporter. Only the dense tensors,
//! attributes and graph fields produced here are needed.
use prost::Message;
pub const FLOAT: i32 = 1;
pub const I64: i32 = 7;
pub const HALF: i32 = 10;
pub const FRAMES: i64 = -1;
pub const SAMPLES: i64 = -2;
pub const BATCH: i64 = -3;

#[derive(Message)]
pub struct Model {
    #[prost(int64, tag = "1")]
    pub ir_version: i64,
    #[prost(string, tag = "2")]
    pub producer_name: String,
    #[prost(string, tag = "3")]
    pub producer_version: String,
    #[prost(message, optional, tag = "7")]
    pub graph: Option<Graph>,
    #[prost(message, repeated, tag = "8")]
    pub opset_import: Vec<Opset>,
    #[prost(message, repeated, tag = "14")]
    pub metadata_props: Vec<Property>,
}
#[derive(Message)]
pub struct Property {
    #[prost(string, tag = "1")]
    pub key: String,
    #[prost(string, tag = "2")]
    pub value: String,
}
#[derive(Message)]
pub struct Opset {
    #[prost(int64, tag = "2")]
    pub version: i64,
}
#[derive(Message)]
pub struct Graph {
    #[prost(message, repeated, tag = "1")]
    pub node: Vec<Node>,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(message, repeated, tag = "5")]
    pub initializer: Vec<Initializer>,
    #[prost(message, repeated, tag = "11")]
    pub input: Vec<ValueInfo>,
    #[prost(message, repeated, tag = "12")]
    pub output: Vec<ValueInfo>,
}
#[derive(Message)]
pub struct Node {
    #[prost(string, repeated, tag = "1")]
    pub input: Vec<String>,
    #[prost(string, repeated, tag = "2")]
    pub output: Vec<String>,
    #[prost(string, tag = "3")]
    pub name: String,
    #[prost(string, tag = "4")]
    pub op_type: String,
    #[prost(message, repeated, tag = "5")]
    pub attribute: Vec<Attribute>,
}
#[derive(Message)]
pub struct Attribute {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(int32, tag = "20")]
    pub r#type: i32,
    #[prost(float, optional, tag = "2")]
    pub f: Option<f32>,
    #[prost(int64, optional, tag = "3")]
    pub i: Option<i64>,
    #[prost(bytes, optional, tag = "4")]
    pub s: Option<Vec<u8>>,
    #[prost(int64, repeated, tag = "8")]
    pub ints: Vec<i64>,
}
impl Attribute {
    pub fn int(name: &str, value: i64) -> Self {
        Self {
            name: name.to_string(),
            r#type: 2,
            i: Some(value),
            ..Self::default()
        }
    }
    pub fn ints(name: &str, values: &[i64]) -> Self {
        Self {
            name: name.to_string(),
            r#type: 7,
            ints: values.to_vec(),
            ..Self::default()
        }
    }
    pub fn float(name: &str, value: f32) -> Self {
        Self {
            name: name.to_string(),
            r#type: 1,
            f: Some(value),
            ..Self::default()
        }
    }
    pub fn string(name: &str, value: &str) -> Self {
        Self {
            name: name.to_string(),
            r#type: 3,
            s: Some(value.as_bytes().to_vec()),
            ..Self::default()
        }
    }
}

#[derive(Message)]
pub struct Initializer {
    #[prost(int64, repeated, tag = "1")]
    pub dims: Vec<i64>,
    #[prost(int32, tag = "2")]
    pub data_type: i32,
    #[prost(string, tag = "8")]
    pub name: String,
    #[prost(bytes, tag = "9")]
    pub raw_data: Vec<u8>,
}
#[derive(Message)]
pub struct ValueInfo {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub r#type: Option<Type>,
}
#[derive(Message)]
pub struct Type {
    #[prost(message, optional, tag = "1")]
    pub tensor_type: Option<TensorType>,
}
#[derive(Message)]
pub struct TensorType {
    #[prost(int32, tag = "1")]
    pub elem_type: i32,
    #[prost(message, optional, tag = "2")]
    pub shape: Option<Shape>,
}
#[derive(Message)]
pub struct Shape {
    #[prost(message, repeated, tag = "1")]
    pub dim: Vec<Dimension>,
}
#[derive(Message)]
pub struct Dimension {
    #[prost(int64, optional, tag = "1")]
    pub dim_value: Option<i64>,
    #[prost(string, optional, tag = "2")]
    pub dim_param: Option<String>,
}
impl ValueInfo {
    pub fn new(name: &str, dtype: i32, shape: &[i64]) -> Self {
        let dim = shape
            .iter()
            .map(|&n| {
                let dynamic = match n {
                    BATCH => Some("batch"),
                    FRAMES => Some("frames"),
                    SAMPLES => Some("samples"),
                    _ => None,
                };
                Dimension {
                    dim_value: dynamic.is_none().then_some(n),
                    dim_param: dynamic.map(String::from),
                }
            })
            .collect();
        Self {
            name: name.to_string(),
            r#type: Some(Type {
                tensor_type: Some(TensorType {
                    elem_type: dtype,
                    shape: Some(Shape { dim }),
                }),
            }),
        }
    }
}
