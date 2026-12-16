//! Minimal GGUF v3 reader: metadata and memory-mapped tensors across split files.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;

/// GGML tensor types that the Qwen4 files use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4K,
    Q6K,
    Iq3Xxs,
    Iq3S,
    Iq4Nl,
    Iq4Xs,
}

impl Ty {
    fn from_id(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Ty::F32,
            1 => Ty::F16,
            8 => Ty::Q8_0,
            12 => Ty::Q4K,
            14 => Ty::Q6K,
            18 => Ty::Iq3Xxs,
            20 => Ty::Iq4Nl,
            21 => Ty::Iq3S,
            23 => Ty::Iq4Xs,
            30 => Ty::BF16,
            other => bail!("unsupported GGML tensor type {other}"),
        })
    }

    /// Returns (values per block, bytes per block).
    pub fn block(self) -> (usize, usize) {
        match self {
            Ty::F32 => (1, 4),
            Ty::F16 | Ty::BF16 => (1, 2),
            Ty::Q8_0 => (32, 34),
            Ty::Q4K => (256, 144),
            Ty::Q6K => (256, 210),
            Ty::Iq3Xxs => (256, 98),
            Ty::Iq3S => (256, 110),
            Ty::Iq4Nl => (32, 18),
            Ty::Iq4Xs => (256, 136),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U64(v) => Some(*v),
            Value::I64(v) => u64::try_from(*v).ok(),
            Value::Bool(v) => Some(u64::from(*v)),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F64(v) => Some(*v),
            Value::U64(v) => Some(*v as f64),
            Value::I64(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(v) => Some(v),
            _ => None,
        }
    }
}

/// One tensor: `dims[0]` is the fastest axis, so a weight `{n_in, n_out}` stores `n_out` rows.
#[derive(Clone, Copy)]
pub struct Tensor {
    pub ty: Ty,
    pub dims: [usize; 4],
    pub n_dims: usize,
    data: *const u8,
    len: usize,
}

// The pointer targets a read-only mapping that lives as long as the `Gguf`.
unsafe impl Send for Tensor {}
unsafe impl Sync for Tensor {}

impl Tensor {
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.data, self.len) }
    }
    /// Identity of the mapped data, used to look up device copies.
    pub fn key(&self) -> usize {
        self.data as usize
    }
    /// Length of one row in values.
    pub fn n_in(&self) -> usize {
        self.dims[0]
    }
    /// Number of rows, all trailing axes folded together.
    pub fn n_rows(&self) -> usize {
        self.dims[1..self.n_dims.max(1)].iter().product::<usize>().max(1)
    }
    pub fn row_bytes(&self) -> usize {
        let (bv, bb) = self.ty.block();
        self.dims[0] / bv * bb
    }
    pub fn row(&self, r: usize) -> &[u8] {
        let rb = self.row_bytes();
        &self.bytes()[r * rb..(r + 1) * rb]
    }
    /// Copies an F32 tensor out of the mapping.
    pub fn f32s(&self) -> Result<Vec<f32>> {
        if self.ty != Ty::F32 {
            bail!("expected an F32 tensor, got {:?}", self.ty);
        }
        Ok(self.bytes().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }
}

pub struct Gguf {
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
    _maps: Vec<Mmap>,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.b.get(self.p..self.p + n).ok_or_else(|| anyhow!("truncated GGUF header"))?;
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U64(self.take(1)?[0] as u64),
            1 => Value::I64(self.take(1)?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::I64(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                // The vocabulary arrays are not needed: the vLLM frontend owns the tokenizer.
                if et == 8 && n > 4096 {
                    for _ in 0..n {
                        let len = self.u64()? as usize;
                        self.take(len)?;
                    }
                    return Ok(Value::Arr(Vec::new()));
                }
                if n > 1 << 20 {
                    let width = match et {
                        0 | 1 | 7 => 1,
                        2 | 3 => 2,
                        4 | 5 | 6 => 4,
                        10 | 11 | 12 => 8,
                        _ => bail!("unsupported large array element type {et}"),
                    };
                    self.take(width * n)?;
                    return Ok(Value::Arr(Vec::new()));
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            other => bail!("unknown GGUF value type {other}"),
        })
    }
}

impl Gguf {
    /// Opens the first shard and every sibling `-0000N-of-0000M.gguf` shard.
    pub fn open(first: &Path) -> Result<Self> {
        let mut out = Gguf { meta: HashMap::new(), tensors: HashMap::new(), _maps: Vec::new() };
        let mut paths = vec![first.to_path_buf()];
        let mut i = 0;
        while i < paths.len() {
            let path = paths[i].clone();
            let split_count = out.load(&path).with_context(|| format!("reading {}", path.display()))?;
            if i == 0 && split_count > 1 {
                paths.extend(shard_paths(first, split_count)?.into_iter().skip(1));
            }
            i += 1;
        }
        Ok(out)
    }

    fn load(&mut self, path: &Path) -> Result<usize> {
        let file = File::open(path)?;
        let map = unsafe { Mmap::map(&file)? };
        let bytes: &[u8] = &map;
        let mut rd = Rd { b: bytes, p: 0 };
        if rd.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = rd.u32()?;
        if version != 3 {
            bail!("unsupported GGUF version {version}");
        }
        let n_tensors = rd.u64()? as usize;
        let n_kv = rd.u64()? as usize;
        let mut split_count = 1usize;
        let mut alignment = 32usize;
        for _ in 0..n_kv {
            let key = rd.string()?;
            let ty = rd.u32()?;
            let value = rd.value(ty)?;
            if key == "split.count" {
                split_count = value.as_u64().unwrap_or(1) as usize;
            }
            if key == "general.alignment" {
                alignment = value.as_u64().unwrap_or(32) as usize;
            }
            self.meta.entry(key).or_insert(value);
        }
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd.string()?;
            let n_dims = rd.u32()? as usize;
            if n_dims > 4 {
                bail!("tensor {name} has {n_dims} axes");
            }
            let mut dims = [1usize; 4];
            for d in dims.iter_mut().take(n_dims) {
                *d = rd.u64()? as usize;
            }
            let ty = rd.u32()?;
            let offset = rd.u64()? as usize;
            infos.push((name, n_dims, dims, ty, offset));
        }
        let base = rd.p.div_ceil(alignment) * alignment;
        for (name, n_dims, dims, ty, offset) in infos {
            let ty = Ty::from_id(ty).with_context(|| format!("tensor {name}"))?;
            let (bv, bb) = ty.block();
            let n: usize = dims.iter().product();
            let len = n / bv * bb;
            let start = base + offset;
            if start + len > bytes.len() {
                bail!("tensor {name} runs past the end of the file");
            }
            let data = unsafe { bytes.as_ptr().add(start) };
            self.tensors.insert(name, Tensor { ty, dims, n_dims, data, len });
        }
        self._maps.push(map);
        Ok(split_count)
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        self.tensors.get(name).copied().ok_or_else(|| anyhow!("missing tensor {name}"))
    }
    pub fn u64(&self, key: &str) -> Result<u64> {
        self.meta.get(key).and_then(Value::as_u64).ok_or_else(|| anyhow!("missing metadata {key}"))
    }
    pub fn f64(&self, key: &str) -> Result<f64> {
        self.meta.get(key).and_then(Value::as_f64).ok_or_else(|| anyhow!("missing metadata {key}"))
    }
    pub fn u64s(&self, key: &str) -> Result<Vec<u64>> {
        let arr = self.meta.get(key).and_then(Value::as_arr).ok_or_else(|| anyhow!("missing metadata {key}"))?;
        arr.iter().map(|v| v.as_u64().ok_or_else(|| anyhow!("{key} holds a non-integer"))).collect()
    }
}

fn shard_paths(first: &Path, count: usize) -> Result<Vec<PathBuf>> {
    let name = first.file_name().and_then(|n| n.to_str()).ok_or_else(|| anyhow!("bad model path"))?;
    let tag = format!("-00001-of-{count:05}.gguf");
    let stem = name.strip_suffix(&tag).ok_or_else(|| anyhow!("{name} is not the first of {count} shards"))?;
    Ok((1..=count).map(|i| first.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf"))).collect())
}
