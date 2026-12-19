//! Data-only parser for PyTorch state dictionaries. The memo stores indices
//! into an arena, so references never clone whole subtrees. There is no
//! Python interpreter and no facility for invoking globals or importing code.
use anyhow::{Context, Result, bail, ensure};
use byteorder::{BigEndian, LittleEndian as Le, ReadBytesExt};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Read};

pub type Id = usize;
#[derive(Debug)]
pub enum Node {
    Scalar(Value),
    Global(String),
    Seq(Vec<Id>),
    Dict(BTreeMap<String, Id>),
    Tensor(Id),
    Storage(Id),
}

pub struct Tree {
    nodes: Vec<Node>,
    pub root: Id,
}
impl Tree {
    pub fn get(&self, id: Id) -> &Node {
        &self.nodes[id]
    }
    pub fn dict(&self, id: Id) -> Result<&BTreeMap<String, Id>> {
        match self.get(id) {
            Node::Dict(m) => Ok(m),
            _ => bail!("expected a dictionary"),
        }
    }
    pub fn seq(&self, id: Id) -> Result<&[Id]> {
        match self.get(id) {
            Node::Seq(s) => Ok(s),
            _ => bail!("expected a sequence"),
        }
    }
    pub fn int(&self, id: Id) -> Result<i64> {
        match self.get(id) {
            Node::Scalar(v) => v.as_i64().context("expected integer"),
            _ => bail!("expected integer"),
        }
    }
    pub fn string(&self, id: Id) -> Result<&str> {
        match self.get(id) {
            Node::Scalar(Value::String(s)) | Node::Global(s) => Ok(s),
            _ => bail!("expected string"),
        }
    }
    pub fn dims(&self, id: Id) -> Result<Vec<i64>> {
        let dims = self.seq(id)?;
        ensure!(dims.len() <= 16, "invalid tensor rank");
        dims.iter().map(|&i| self.int(i)).collect()
    }
    pub fn json(&self, id: Id, depth: usize, budget: &mut usize) -> Result<Value> {
        ensure!(depth < 64 && *budget > 0, "excessive checkpoint metadata");
        *budget -= 1;
        Ok(match self.get(id) {
            Node::Scalar(v) => {
                if let Some(s) = v.as_str() {
                    *budget = budget.checked_sub(s.len()).context("metadata too large")?;
                }
                v.clone()
            }
            Node::Seq(s) => Value::Array(
                s.iter()
                    .map(|&i| self.json(i, depth + 1, budget))
                    .collect::<Result<_>>()?,
            ),
            Node::Dict(m) => Value::Object(
                m.iter()
                    .map(|(k, &i)| Ok((k.clone(), self.json(i, depth + 1, budget)?)))
                    .collect::<Result<_>>()?,
            ),
            _ => Value::Null,
        })
    }
}

fn pop(stack: &mut Vec<Id>) -> Result<Id> {
    stack.pop().context("missing pickle operand")
}
fn marked(stack: &mut Vec<Id>, marks: &mut Vec<usize>) -> Result<Vec<Id>> {
    let start = marks.pop().context("missing pickle mark")?;
    ensure!(start <= stack.len(), "invalid pickle mark");
    Ok(stack.split_off(start))
}
fn utf8(data: &mut &[u8], len: usize) -> Result<String> {
    let bytes = data.get(..len).context("truncated string")?;
    *data = &data[len..];
    Ok(String::from_utf8(bytes.to_vec())?)
}

pub fn decode(mut data: &[u8]) -> Result<Tree> {
    let mut tree = Tree {
        nodes: Vec::new(),
        root: 0,
    };
    let mut stack = Vec::new();
    let mut memo = HashMap::<u32, Id>::new();
    let mut marks = Vec::new();
    let mut key_budget = 16_777_216usize;
    loop {
        ensure!(
            tree.nodes.len() < 1_000_000 && stack.len() < 500_000 && marks.len() < 512,
            "excessive pickle complexity"
        );
        let op = data.read_u8()?;
        let node = match op {
            b'.' => {
                tree.root = pop(&mut stack)?;
                return Ok(tree);
            }
            0x80 => {
                ensure!(data.read_u8()? <= 5, "unsupported pickle version");
                continue;
            }
            0x95 => {
                data.read_u64::<Le>()?;
                continue;
            }
            b'(' => {
                marks.push(stack.len());
                continue;
            }
            b'X' | 0x8c | 0x8d | b'U' | b'T' => {
                let len = match op {
                    0x8c | b'U' => data.read_u8()? as usize,
                    0x8d => usize::try_from(data.read_u64::<Le>()?)?,
                    _ => data.read_u32::<Le>()? as usize,
                };
                Node::Scalar(Value::String(utf8(&mut data, len)?))
            }
            b'c' => {
                let mut module = String::new();
                let mut name = String::new();
                data.read_line(&mut module)?;
                data.read_line(&mut name)?;
                Node::Global(format!("{} {}", module.trim(), name.trim()))
            }
            0x93 => {
                let name = tree.string(pop(&mut stack)?)?;
                let module = tree.string(pop(&mut stack)?)?;
                ensure!(name.len() + module.len() <= 256, "invalid global");
                Node::Global(format!("{module} {name}"))
            }
            b'J' => Node::Scalar(json!(data.read_i32::<Le>()?)),
            b'K' => Node::Scalar(json!(data.read_u8()?)),
            b'M' => Node::Scalar(json!(data.read_u16::<Le>()?)),
            0x8a | 0x8b => {
                let n = if op == 0x8a {
                    data.read_u8()? as usize
                } else {
                    data.read_u32::<Le>()? as usize
                };
                ensure!(n <= 8, "integer too large");
                let mut bytes = [0u8; 8];
                data.read_exact(&mut bytes[..n])?;
                if n > 0 && bytes[n - 1] >= 128 {
                    bytes[n..].fill(255);
                }
                Node::Scalar(json!(i64::from_le_bytes(bytes)))
            }
            b'G' => Node::Scalar(json!(data.read_f64::<BigEndian>()?)),
            b'N' => Node::Scalar(Value::Null),
            0x88 | 0x89 => Node::Scalar(json!(op == 0x88)),
            b']' | b')' => Node::Seq(vec![]),
            b'}' => Node::Dict(BTreeMap::new()),
            b't' | b'l' => Node::Seq(marked(&mut stack, &mut marks)?),
            0x85..=0x87 => {
                let n = usize::from(op - 0x84);
                ensure!(stack.len() >= n, "short tuple");
                Node::Seq(stack.split_off(stack.len() - n))
            }
            b'q' | b'r' | 0x94 => {
                let idx = match op {
                    b'q' => data.read_u8()? as u32,
                    b'r' => data.read_u32::<Le>()?,
                    _ => memo.len() as u32,
                };
                memo.insert(idx, *stack.last().context("memo without operand")?);
                continue;
            }
            b'h' | b'j' => {
                let idx = if op == b'h' {
                    data.read_u8()? as u32
                } else {
                    data.read_u32::<Le>()?
                };
                stack.push(*memo.get(&idx).context("invalid pickle memo")?);
                continue;
            }
            b'u' | b's' | b'a' | b'e' => {
                let args = match op {
                    b's' => {
                        let value = pop(&mut stack)?;
                        vec![pop(&mut stack)?, value]
                    }
                    b'a' => vec![pop(&mut stack)?],
                    _ => marked(&mut stack, &mut marks)?,
                };
                let dest = *stack.last().context("missing collection")?;
                if op == b's' || op == b'u' {
                    ensure!(args.len() % 2 == 0, "odd dictionary size");
                    for pair in args.as_chunks::<2>().0 {
                        let key = match tree.get(pair[0]) {
                            Node::Scalar(Value::String(s)) => {
                                key_budget =
                                    key_budget.checked_sub(s.len()).context("oversized keys")?;
                                s.clone()
                            }
                            Node::Scalar(Value::Number(n)) => n.to_string(),
                            _ => bail!("unsupported dictionary key"),
                        };
                        let Node::Dict(m) = &mut tree.nodes[dest] else {
                            bail!("expected dictionary")
                        };
                        m.insert(key, pair[1]);
                    }
                } else {
                    let Node::Seq(s) = &mut tree.nodes[dest] else {
                        bail!("expected sequence")
                    };
                    s.extend(args);
                }
                continue;
            }
            b'Q' => Node::Storage(pop(&mut stack)?),
            b'R' => {
                let args = pop(&mut stack)?;
                let func = pop(&mut stack)?;
                let Node::Global(name) = tree.get(func) else {
                    bail!("expected pickle global")
                };
                match name.as_str() {
                    "collections OrderedDict" | "builtins dict" => Node::Dict(BTreeMap::new()),
                    "torch._utils _rebuild_tensor_v2" | "torch._utils _rebuild_tensor" => {
                        Node::Tensor(args)
                    }
                    "torch._utils _rebuild_parameter"
                    | "torch._utils _rebuild_parameter_with_state" => {
                        stack.push(*tree.seq(args)?.first().context("empty parameter")?);
                        continue;
                    }
                    _ => bail!("unsupported checkpoint global {name:.150}"),
                }
            }
            b'b' | b'0' => {
                pop(&mut stack)?;
                continue;
            } // Ignore OrderedDict._metadata.
            _ => bail!("unsupported checkpoint opcode 0x{op:02x}"),
        };
        stack.push(tree.nodes.len());
        tree.nodes.push(node);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unknown_reducers_and_truncation() {
        for data in [
            b"cunknown\nfunction\n)R.".as_slice(),
            b"X\xff\xff\xff\xff",
            b"\x85",
            b"(u",
            b"h\x00.",
        ] {
            assert!(decode(data).is_err());
        }
    }
}
