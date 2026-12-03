//! Minimal protobuf wire-format rewrite of the pinned ONNX graph for Core ML.
//!
//! ONNX Runtime's Core ML EP does not support `ReduceL2`. The pinned graph has 334 of them
//! (RMSNorm), which splits the model into 38 Core ML partitions with CPU hops in between.
//! Here each `ReduceL2(x, axes, keepdims)` becomes `Sqrt(ReduceSum(Mul(x, x), axes))`,
//! which is mathematically identical and lets Core ML take the whole graph as one partition.
//! Everything else (including the weights) is copied byte for byte.

use anyhow::{Context, Result, bail, ensure};

const WT_VARINT: u8 = 0;
const WT_I64: u8 = 1;
const WT_LEN: u8 = 2;
const WT_I32: u8 = 5;

struct Field<'a> {
    number: u64,
    wire: u8,
    /// Whole field including key, for verbatim copying.
    raw: &'a [u8],
    /// Varint value (WT_VARINT) or payload (WT_LEN).
    varint: u64,
    payload: &'a [u8],
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *buf.get(*pos).context("Truncated varint")?;
        *pos += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    bail!("Varint too long")
}

fn fields(buf: &[u8]) -> impl Iterator<Item = Result<Field<'_>>> {
    let mut pos = 0;
    std::iter::from_fn(move || {
        if pos >= buf.len() {
            return None;
        }
        Some((|| {
            let start = pos;
            let key = read_varint(buf, &mut pos)?;
            let (number, wire) = (key >> 3, (key & 7) as u8);
            let (mut varint, mut payload) = (0, &buf[0..0]);
            match wire {
                WT_VARINT => varint = read_varint(buf, &mut pos)?,
                WT_I64 => pos += 8,
                WT_I32 => pos += 4,
                WT_LEN => {
                    let len = usize::try_from(read_varint(buf, &mut pos)?)?;
                    let end = pos.checked_add(len).context("Length overflow")?;
                    payload = buf.get(pos..end).context("Truncated field")?;
                    pos = end;
                }
                _ => bail!("Unsupported protobuf wire type {wire}"),
            }
            ensure!(pos <= buf.len(), "Truncated field");
            Ok(Field {
                number,
                wire,
                raw: &buf[start..pos],
                varint,
                payload,
            })
        })())
    })
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}
fn put_len(out: &mut Vec<u8>, number: u64, payload: &[u8]) {
    put_varint(out, (number << 3) | u64::from(WT_LEN));
    put_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}
fn put_int(out: &mut Vec<u8>, number: u64, v: i64) {
    put_varint(out, number << 3);
    put_varint(out, v as u64);
}

fn node(op: &str, name: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for i in inputs {
        put_len(&mut n, 1, i.as_bytes());
    }
    for o in outputs {
        put_len(&mut n, 2, o.as_bytes());
    }
    put_len(&mut n, 3, name.as_bytes());
    put_len(&mut n, 4, op.as_bytes());
    for a in attrs {
        put_len(&mut n, 5, a);
    }
    n
}

fn int_attr(name: &str, v: i64) -> Vec<u8> {
    let mut a = Vec::new();
    put_len(&mut a, 1, name.as_bytes());
    put_int(&mut a, 3, v);
    put_int(&mut a, 20, 2); // AttributeType::INT
    a
}

fn int64_tensor_attr(name: &str, values: &[i64]) -> Vec<u8> {
    let mut t = Vec::new();
    put_int(&mut t, 1, values.len() as i64); // dims
    put_int(&mut t, 2, 7); // DataType::INT64
    let mut packed = Vec::new();
    for v in values {
        put_varint(&mut packed, *v as u64);
    }
    put_len(&mut t, 7, &packed); // int64_data
    let mut a = Vec::new();
    put_len(&mut a, 1, name.as_bytes());
    put_len(&mut a, 5, &t);
    put_int(&mut a, 20, 4); // AttributeType::TENSOR
    a
}

/// Returns the replacement nodes when `raw` is a ReduceL2 NodeProto.
fn rewrite_node(raw: &[u8]) -> Result<Option<Vec<Vec<u8>>>> {
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    let (mut name, mut op, mut domain) = ("", "", "");
    let (mut axes, mut keepdims) = (None, 1i64);
    for f in fields(raw) {
        let f = f?;
        match (f.number, f.wire) {
            (1, WT_LEN) => inputs.push(std::str::from_utf8(f.payload)?),
            (2, WT_LEN) => outputs.push(std::str::from_utf8(f.payload)?),
            (3, WT_LEN) => name = std::str::from_utf8(f.payload)?,
            (4, WT_LEN) => op = std::str::from_utf8(f.payload)?,
            (7, WT_LEN) => domain = std::str::from_utf8(f.payload)?,
            _ => {}
        }
    }
    if op != "ReduceL2" || !(domain.is_empty() || domain == "ai.onnx") {
        return Ok(None);
    }
    for f in fields(raw) {
        let f = f?;
        if f.number != 5 || f.wire != WT_LEN {
            continue;
        }
        let (mut attr_name, mut i, mut ints) = ("", 0i64, Vec::new());
        for a in fields(f.payload) {
            let a = a?;
            match (a.number, a.wire) {
                (1, WT_LEN) => attr_name = std::str::from_utf8(a.payload)?,
                (3, WT_VARINT) => i = a.varint as i64,
                (8, WT_VARINT) => ints.push(a.varint as i64),
                (8, WT_LEN) => {
                    let mut p = 0;
                    while p < a.payload.len() {
                        ints.push(read_varint(a.payload, &mut p)? as i64);
                    }
                }
                _ => {}
            }
        }
        match attr_name {
            "axes" => axes = Some(ints),
            "keepdims" => keepdims = i,
            other => bail!("Unexpected ReduceL2 attribute {other}"),
        }
    }
    ensure!(
        inputs.len() == 1 && outputs.len() == 1,
        "ReduceL2 with axes input is not supported"
    );
    let axes = axes.context("ReduceL2 without axes is not supported")?;
    // "yavi" is the tool's former name. The suffix is part of the derived graph, whose SHA-256 is
    // pinned (`coreml_sha`) and keys the Core ML compile cache, so it stays.
    let p = format!(
        "{}__yavi_l2",
        if name.is_empty() { outputs[0] } else { name }
    );
    let (ax, sq, sum) = (format!("{p}_axes"), format!("{p}_sq"), format!("{p}_sum"));
    Ok(Some(vec![
        node(
            "Constant",
            &ax,
            &[],
            &[&ax],
            &[int64_tensor_attr("value", &axes)],
        ),
        node("Mul", &sq, &[inputs[0], inputs[0]], &[&sq], &[]),
        node(
            "ReduceSum",
            &sum,
            &[&sq, &ax],
            &[&sum],
            &[int_attr("keepdims", keepdims)],
        ),
        node("Sqrt", &format!("{p}_sqrt"), &[&sum], &[outputs[0]], &[]),
    ]))
}

/// Rewrite every ReduceL2 node and add `COREML_CACHE_KEY` metadata.
/// Returns the new model bytes and the number of rewritten nodes.
pub fn rewrite_reduce_l2(model: &[u8], cache_key: &str) -> Result<(Vec<u8>, usize)> {
    ensure!(
        !cache_key.is_empty() && cache_key.chars().all(|c| c.is_ascii_alphanumeric()),
        "Core ML cache key must be alphanumeric"
    );
    let mut out = Vec::with_capacity(model.len() + (1 << 20));
    let mut count = 0;
    let mut saw_graph = false;
    for f in fields(model) {
        let f = f?;
        if f.number == 7 && f.wire == WT_LEN {
            ensure!(!saw_graph, "Multiple graphs in model");
            saw_graph = true;
            let mut graph = Vec::with_capacity(f.payload.len() + (1 << 20));
            for g in fields(f.payload) {
                let g = g?;
                if g.number == 1 && g.wire == WT_LEN {
                    if let Some(nodes) = rewrite_node(g.payload)? {
                        count += 1;
                        for n in nodes {
                            put_len(&mut graph, 1, &n);
                        }
                        continue;
                    }
                }
                graph.extend_from_slice(g.raw);
            }
            put_len(&mut out, 7, &graph);
        } else {
            out.extend_from_slice(f.raw);
        }
    }
    ensure!(saw_graph, "Model has no graph");
    let mut entry = Vec::new();
    put_len(&mut entry, 1, b"COREML_CACHE_KEY");
    put_len(&mut entry, 2, cache_key.as_bytes());
    put_len(&mut out, 14, &entry);
    Ok((out, count))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_with(nodes: &[Vec<u8>]) -> Vec<u8> {
        let mut graph = Vec::new();
        for n in nodes {
            put_len(&mut graph, 1, n);
        }
        put_len(&mut graph, 2, b"g");
        let mut m = Vec::new();
        put_int(&mut m, 1, 8);
        put_len(&mut m, 7, &graph);
        m
    }

    fn ops(model: &[u8]) -> Vec<String> {
        let graph = fields(model)
            .map(Result::unwrap)
            .find(|f| f.number == 7)
            .unwrap()
            .payload;
        fields(graph)
            .map(Result::unwrap)
            .filter(|f| f.number == 1)
            .map(|f| {
                let op = fields(f.payload)
                    .map(Result::unwrap)
                    .find(|a| a.number == 4)
                    .unwrap();
                String::from_utf8(op.payload.to_vec()).unwrap()
            })
            .collect()
    }

    #[test]
    fn replaces_reduce_l2_and_keeps_other_nodes() {
        let mut axes = Vec::new();
        put_len(&mut axes, 1, b"axes");
        put_int(&mut axes, 8, -1);
        put_int(&mut axes, 20, 7);
        let l2 = node(
            "ReduceL2",
            "n",
            &["x"],
            &["y"],
            &[axes, int_attr("keepdims", 1)],
        );
        let relu = node("Relu", "r", &["y"], &["z"], &[]);
        let (out, count) = rewrite_reduce_l2(&model_with(&[l2, relu.clone()]), "k1").unwrap();
        assert_eq!(count, 1);
        assert_eq!(ops(&out), ["Constant", "Mul", "ReduceSum", "Sqrt", "Relu"]);
        // Untouched nodes are copied verbatim.
        assert!(out.windows(relu.len()).any(|w| w == relu));
        assert!(out.windows(16).any(|w| w == b"COREML_CACHE_KEY"));
    }

    #[test]
    fn rejects_reduce_l2_without_axes() {
        let l2 = node("ReduceL2", "n", &["x"], &["y"], &[]);
        assert!(rewrite_reduce_l2(&model_with(&[l2]), "k").is_err());
    }
}
