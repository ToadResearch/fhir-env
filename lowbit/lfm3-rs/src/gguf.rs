//! Minimal GGUF v2/v3 reader over a memory map.
use anyhow::{bail, Result};
use std::collections::HashMap;

/// the file's bytes: a lazy memory map (native) or an owned buffer (wasm / tests)
pub enum Data {
    #[cfg(not(target_arch = "wasm32"))]
    Map(memmap2::Mmap),
    Owned(Vec<u8>),
}
impl std::ops::Deref for Data {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Data::Map(m) => m,
            Data::Owned(v) => v,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32), Bool(bool),
    Str(String), Arr(Vec<Value>), U64(u64), I64(i64), F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64, Value::I8(v) => v as u64, Value::U16(v) => v as u64,
            Value::I16(v) => v as u64, Value::U32(v) => v as u64, Value::I32(v) => v as u64,
            Value::U64(v) => v, Value::I64(v) => v as u64, Value::Bool(v) => v as u64,
            _ => return None,
        })
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self { Value::F32(v) => Some(v), Value::F64(v) => Some(v as f32), _ => self.as_u64().map(|v| v as f32) }
    }
    pub fn as_str(&self) -> Option<&str> { if let Value::Str(s) = self { Some(s) } else { None } }
    pub fn as_arr(&self) -> Option<&[Value]> { if let Value::Arr(a) = self { Some(a) } else { None } }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // ggml order: dims[0] is the contiguous (row) length
    pub ty: u32,
    pub offset: u64,
}

pub struct Gguf {
    pub data: Data,
    pub kv: HashMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub by_name: HashMap<String, usize>,
    pub data_start: usize,
}

struct Cur<'a> { b: &'a [u8], p: usize }
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() { bail!("gguf: truncated header"); }
        let s = &self.b[self.p..self.p + n]; self.p += n; Ok(s)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn str(&mut self) -> Result<String> { let n = self.u64()? as usize; Ok(String::from_utf8_lossy(self.take(n)?).into_owned()) }
    fn val(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U8(self.take(1)?[0]), 1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into()?)),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into()?)),
            4 => Value::U32(self.u32()?), 5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)), 7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => { let et = self.u32()?; let n = self.u64()? as usize; let mut v = Vec::with_capacity(n.min(1 << 20));
                   for _ in 0..n { v.push(self.val(et)?); } Value::Arr(v) }
            10 => Value::U64(self.u64()?), 11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => bail!("gguf: unknown value type {t}"),
        })
    }
}

impl Gguf {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &str) -> Result<Self> {
        use anyhow::Context;
        let f = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
        // lazy map: pages are read once into per-thread slabs by Model::place and then released
        let mmap = unsafe { memmap2::Mmap::map(&f)? };
        Self::parse(Data::Map(mmap))
    }
    pub fn from_bytes(b: Vec<u8>) -> Result<Self> { Self::parse(Data::Owned(b)) }
    fn parse(data: Data) -> Result<Self> {
        let mut c = Cur { b: &data, p: 0 };
        if c.take(4)? != b"GGUF" { bail!("not a GGUF file"); }
        let ver = c.u32()?;
        if ver < 2 { bail!("GGUF v{ver} unsupported"); }
        let nt = c.u64()? as usize; let nkv = c.u64()? as usize;
        let mut kv = HashMap::new();
        for _ in 0..nkv { let k = c.str()?; let t = c.u32()?; let v = c.val(t)?; kv.insert(k, v); }
        let mut tensors = Vec::with_capacity(nt);
        for _ in 0..nt {
            let name = c.str()?; let nd = c.u32()? as usize;
            let mut dims = Vec::with_capacity(nd); for _ in 0..nd { dims.push(c.u64()?); }
            let ty = c.u32()?; let offset = c.u64()?;
            tensors.push(TensorInfo { name, dims, ty, offset });
        }
        let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
        let data_start = c.p.div_ceil(align) * align;
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Gguf { data, kv, tensors, by_name, data_start })
    }
    /// ask the OS to start reading a mapped byte range ahead of use (load-time read-ahead); no-op otherwise
    pub fn prefetch(&self, bytes: &[u8]) {
        #[cfg(all(unix, not(target_arch = "wasm32")))]
        if let Data::Map(_) = self.data {
            let page = 4096usize;
            let a = bytes.as_ptr() as usize / page * page;
            let e = bytes.as_ptr() as usize + bytes.len();
            unsafe { libc::madvise(a as *mut libc::c_void, e - a, libc::MADV_WILLNEED); }
        }
        let _ = bytes;
    }
    /// drop the process's pages of a mapped byte range (after it was copied elsewhere); no-op otherwise
    pub fn release(&self, bytes: &[u8]) {
        #[cfg(all(unix, not(target_arch = "wasm32")))]
        if let Data::Map(_) = self.data {
            let page = 4096usize;
            let a = (bytes.as_ptr() as usize).div_ceil(page) * page;
            let e = (bytes.as_ptr() as usize + bytes.len()) / page * page;
            if e > a { unsafe { libc::madvise(a as *mut libc::c_void, e - a, libc::MADV_DONTNEED); } }
        }
        let _ = bytes;
    }
    pub fn get(&self, k: &str) -> Option<&Value> { self.kv.get(k) }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> { self.by_name.get(name).map(|&i| &self.tensors[i]) }
    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        let n = crate::quant::row_bytes(t.ty, t.dims[0] as usize) * t.dims[1..].iter().product::<u64>() as usize;
        let s = self.data_start + t.offset as usize;
        &self.data[s..s + n]
    }
}
