//! Telluda backend: the engine's CUDA kernels run on the Mac's Metal GPU.
//!
//! Telluda exports the CUDA driver API (`cuInit`, `cuModuleLoad`, `cuLaunchKernel`, ...) and
//! translates PTX to Metal. The library is opened at run time, so the engine also runs without it.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::path::Path;
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;

use crate::gguf::{Tensor, Ty};

/// A device address. With memory pools the top bits carry the pool.
pub type CuPtr = u64;

/// A kernel argument.
#[derive(Clone, Copy)]
pub enum Arg {
    P(CuPtr),
    I(i32),
    F(f32),
}

/// Kernel indices into the per-pool table.
pub const K_MM: usize = 0;
pub const K_HC_NORM: usize = 3;
pub const K_PREP_LO: usize = 4;
pub const K_GATED_MEAN: usize = 5;
pub const K_HC_COMBINE: usize = 6;
pub const K_SILU_MUL: usize = 7;
pub const K_FFN_CUR: usize = 8;
const KERNEL_NAMES: [&str; 9] = ["mm_i8", "exp_gate_up", "exp_down", "hc_norm", "prep_lo", "gated_mean", "hc_combine", "silu_mul", "ffn_cur"];
type Handle = *mut c_void;

/// Nanoseconds spent waiting for the device lock, running dense calls and running expert calls.
pub static GPU_TIME: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

struct Busy(std::time::Instant, usize);
impl Drop for Busy {
    fn drop(&mut self) {
        GPU_TIME[self.1].fetch_add(self.0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Columns one kernel launch handles (`MAXC` in kernels/qwen4.cu).
const MAX_COLS: usize = 8;

struct Api {
    mem_alloc: unsafe extern "C" fn(*mut CuPtr, usize) -> c_int,
    htod: unsafe extern "C" fn(CuPtr, *const c_void, usize) -> c_int,
    dtoh: unsafe extern "C" fn(*mut c_void, CuPtr, usize) -> c_int,
    launch: unsafe extern "C" fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void) -> c_int,
    sync: unsafe extern "C" fn() -> c_int,
    last_error: Option<unsafe extern "C" fn(*mut c_char, c_int)>,
}

#[derive(Default, Clone, Copy)]
struct Scratch {
    x: (CuPtr, usize),
    y: (CuPtr, usize),
}

#[derive(Default)]
struct ExpScratch {
    x: (CuPtr, usize),
    job: (CuPtr, usize),
    act: (CuPtr, usize),
    out: (CuPtr, usize),
}

/// The experts of one layer that live on the device, in the word-packed layout of the kernels.
pub struct DevExperts {
    gate: CuPtr,
    up: CuPtr,
    down: CuPtr,
    /// Device slot of every expert, or -1 when the expert stays on the CPU.
    pub slot: Vec<i32>,
    n_in: usize,
    n_ff: usize,
    pool: usize,
}

/// Device copies of the IQ3 codebooks.
#[derive(Clone, Copy)]
pub struct DevGrids {
    xxs: CuPtr,
    s: CuPtr,
}

/// The codebooks of every pool.
pub type PoolGrids = Vec<DevGrids>;

pub struct Gpu {
    api: Api,
    /// Kernels of every pool as [dense, expert gate and up, expert down]: Telluda binds a module to one pool.
    kernels: Vec<[Handle; 9]>,
    set_pool: Option<unsafe extern "C" fn(c_int) -> c_int>,
    /// Memory pools of the Telluda context (`TELLUDA_POOLS` adds pools after the first).
    pub pools: usize,
    /// Serialises whole call sequences: several engine streams share the one device.
    call_lock: Mutex<()>,
    /// One scratch pair per pool, so a kernel never mixes pointers of two pools.
    scratch: Mutex<Vec<Scratch>>,
    exp_scratch: Mutex<Vec<ExpScratch>>,
    pub device: String,
    _lib: Library,
}

// The handles are opaque tokens of the Telluda context, and every launch takes the scratch lock.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// A weight tensor that lives in device memory.
#[derive(Clone, Copy)]
pub struct DevWeight {
    ptr: CuPtr,
    n_in: usize,
    pool: usize,
}

impl DevWeight {
    pub fn pool(&self) -> usize {
        self.pool
    }
}

impl Gpu {
    /// Whether a kernel exists for the weight format.
    pub fn supports(ty: Ty) -> bool {
        matches!(ty, Ty::Q8_0 | Ty::Q6K)
    }

    pub fn open(lib: &Path, ptx: &Path) -> Result<Self> {
        unsafe {
            let l = Library::new(lib).with_context(|| format!("opening {}", lib.display()))?;
            macro_rules! sym {
                ($name:literal, $ty:ty) => {
                    *l.get::<$ty>($name).with_context(|| format!("symbol {} is missing", String::from_utf8_lossy($name)))?
                };
            }
            let init = sym!(b"cuInit", unsafe extern "C" fn(c_uint) -> c_int);
            let device_get = sym!(b"cuDeviceGet", unsafe extern "C" fn(*mut c_int, c_int) -> c_int);
            let device_name = sym!(b"cuDeviceGetName", unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int);
            let ctx_create = sym!(b"cuCtxCreate_v2", unsafe extern "C" fn(*mut Handle, c_uint, c_int) -> c_int);
            let module_load = sym!(b"cuModuleLoad", unsafe extern "C" fn(*mut Handle, *const c_char) -> c_int);
            let get_fn = sym!(b"cuModuleGetFunction", unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int);
            let api = Api {
                mem_alloc: sym!(b"cuMemAlloc_v2", unsafe extern "C" fn(*mut CuPtr, usize) -> c_int),
                htod: sym!(b"cuMemcpyHtoD_v2", unsafe extern "C" fn(CuPtr, *const c_void, usize) -> c_int),
                dtoh: sym!(b"cuMemcpyDtoH_v2", unsafe extern "C" fn(*mut c_void, CuPtr, usize) -> c_int),
                launch: sym!(
                    b"cuLaunchKernel",
                    unsafe extern "C" fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void) -> c_int
                ),
                sync: sym!(b"cuCtxSynchronize", unsafe extern "C" fn() -> c_int),
                last_error: l.get::<unsafe extern "C" fn(*mut c_char, c_int)>(b"telludaLastError").ok().map(|s| *s),
            };
            let ck = |code: c_int, what: &str| -> Result<()> {
                if code == 0 {
                    return Ok(());
                }
                Err(anyhow!("{what} failed with CUDA error {code}: {}", last_error(&api)))
            };
            ck(init(0), "cuInit")?;
            let mut dev: c_int = 0;
            ck(device_get(&mut dev, 0), "cuDeviceGet")?;
            let mut name = [0 as c_char; 128];
            ck(device_name(name.as_mut_ptr(), 128, dev), "cuDeviceGetName")?;
            let device = std::ffi::CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut ctx: Handle = std::ptr::null_mut();
            ck(ctx_create(&mut ctx, 0, dev), "cuCtxCreate")?;
            let set_pool = l.get::<unsafe extern "C" fn(c_int) -> c_int>(b"telludaSetPool").ok().map(|s| *s);
            let pools = l.get::<unsafe extern "C" fn() -> c_int>(b"telludaPoolCount").ok().map_or(1, |s| (*s)().max(1) as usize);
            // `cuModuleLoad` binds every kernel to pool 0. Telluda's lazy loader binds a module to
            // the pool that is current when it is loaded, so each pool gets its own module.
            let lazy_load = l.get::<unsafe extern "C" fn(*mut Handle, *const c_char, usize) -> c_int>(b"telludaLazyModuleLoad").ok().map(|s| *s);
            let lazy_fn = l.get::<unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int>(b"telludaLazyGetFunction").ok().map(|s| *s);
            let ptx_text = std::fs::read(ptx).with_context(|| format!("reading {}", ptx.display()))?;
            let ptx_c = CString::new(ptx.to_string_lossy().as_bytes())?;
            let lazy = pools > 1;
            if lazy && (lazy_load.is_none() || lazy_fn.is_none()) {
                bail!("this Telluda build has memory pools but no lazy module loader");
            }
            let mut kernels: Vec<[Handle; 9]> = Vec::with_capacity(pools);
            for pool in 0..pools {
                if let Some(f) = set_pool {
                    ck(f(pool as c_int), "telludaSetPool")?;
                }
                let mut module: Handle = std::ptr::null_mut();
                if lazy {
                    ck(lazy_load.unwrap()(&mut module, ptx_text.as_ptr().cast(), ptx_text.len()), "telludaLazyModuleLoad")?;
                } else {
                    ck(module_load(&mut module, ptx_c.as_ptr()), "cuModuleLoad")?;
                }
                let mut set = [std::ptr::null_mut(); 9];
                for (slot, name) in set.iter_mut().zip(KERNEL_NAMES) {
                    let c = CString::new(name)?;
                    let code = if lazy { lazy_fn.unwrap()(slot, module, c.as_ptr()) } else { get_fn(slot, module, c.as_ptr()) };
                    ck(code, name)?;
                }
                kernels.push(set);
            }
            if let Some(sp) = set_pool {
                ck(sp(0), "telludaSetPool")?;
            }
            Ok(Gpu {
                api,
                kernels,
                set_pool,
                pools,
                call_lock: Mutex::new(()),
                scratch: Mutex::new(vec![Scratch::default(); pools]),
                exp_scratch: Mutex::new((0..pools).map(|_| ExpScratch::default()).collect()),
                device,
                _lib: l,
            })
        }
    }

    /// Selects the pool that later allocations come from.
    pub fn use_pool(&self, pool: usize) -> Result<()> {
        match self.set_pool {
            Some(f) if pool < self.pools => self.ck(unsafe { f(pool as c_int) }, "telludaSetPool"),
            _ if pool == 0 => Ok(()),
            _ => bail!("Telluda has no memory pool {pool}: set TELLUDA_POOLS"),
        }
    }

    fn ck(&self, code: c_int, what: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        Err(anyhow!("{what} failed with CUDA error {code}: {}", last_error(&self.api)))
    }

    /// Device bytes a tensor takes in the packed layout: five words per 16 values.
    pub fn packed_bytes(t: &Tensor) -> usize {
        t.n_rows() * t.n_in() / 16 * 20
    }

    /// Repacks a Q8_0 or Q6_K weight and copies it into device memory of `pool`.
    pub fn upload(&self, t: &Tensor, pool: usize) -> Result<DevWeight> {
        if !Self::supports(t.ty) || t.n_in() % 16 != 0 {
            bail!("no GPU kernel for {:?} weights with rows of {}", t.ty, t.n_in());
        }
        let mut words: Vec<u32> = Vec::with_capacity(Self::packed_bytes(t) / 4);
        for r in 0..t.n_rows() {
            pack_i8(t.ty, t.row(r), &mut words);
        }
        self.use_pool(pool)?;
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
        let ptr = self.alloc_bytes(bytes)?;
        self.use_pool(0)?;
        Ok(DevWeight { ptr, n_in: t.n_in(), pool })
    }

    /// Same contract as `quant::matmul`, with the weight in device memory.
    pub fn matmul(&self, w: &DevWeight, row0: usize, n_rows: usize, xs: &[f32], n_cols: usize, out: &mut [f32]) -> Result<()> {
        let n_in = w.n_in;
        assert_eq!(xs.len(), n_in * n_cols, "matmul input size");
        assert_eq!(out.len(), n_rows * n_cols, "matmul output size");
        // One block per row. A thread owns `g` groups of 16 values, at most 256 threads per block.
        let threads = (n_in / 16).min(256);
        let g = n_in / 16 / threads;
        if !threads.is_power_of_two() || threads * g * 16 != n_in {
            bail!("the dense kernel needs a power-of-two row length, got {n_in}");
        }
        let waited = std::time::Instant::now();
        let _device = self.call_lock.lock().unwrap();
        GPU_TIME[0].fetch_add(waited.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let _busy = Busy(std::time::Instant::now(), 1);
        let mut all = self.scratch.lock().unwrap();
        let s = &mut all[w.pool];
        self.use_pool(w.pool)?;
        for (xc, yc) in xs.chunks(n_in * MAX_COLS).zip(out.chunks_mut(n_rows * MAX_COLS)) {
            let cols = xc.len() / n_in;
            let (xb, yb) = (xc.len() * 4, yc.len() * 4);
            self.grow(&mut s.x, xb.max(n_in * MAX_COLS * 4))?;
            self.grow(&mut s.y, yb)?;
            unsafe {
                self.ck((self.api.htod)(s.x.0, xc.as_ptr().cast(), xb), "cuMemcpyHtoD")?;
                let mut wptr: CuPtr = w.ptr + (row0 * (n_in / 16) * 20) as u64;
                let (mut xptr, mut yptr) = (s.x.0, s.y.0);
                let (mut rows, mut nin, mut nc, mut gg) = (n_rows as c_int, n_in as c_int, cols as c_int, g as c_int);
                let mut args: [*mut c_void; 7] = [
                    (&mut wptr as *mut CuPtr).cast(),
                    (&mut xptr as *mut CuPtr).cast(),
                    (&mut yptr as *mut CuPtr).cast(),
                    (&mut rows as *mut c_int).cast(),
                    (&mut nin as *mut c_int).cast(),
                    (&mut nc as *mut c_int).cast(),
                    (&mut gg as *mut c_int).cast(),
                ];
                self.ck(
                    (self.api.launch)(self.kernels[w.pool][0], n_rows as c_uint, 1, 1, threads as c_uint, 1, 1, 0, std::ptr::null_mut(), args.as_mut_ptr(), std::ptr::null_mut()),
                    "cuLaunchKernel",
                )?;
                self.ck((self.api.sync)(), "cuCtxSynchronize")?;
                self.ck((self.api.dtoh)(yc.as_mut_ptr().cast(), s.y.0, yb), "cuMemcpyDtoH")?;
            }
        }
        self.use_pool(0)
    }

    /// Queues one kernel of `pool` without waiting for it.
    pub fn launch(&self, pool: usize, kernel: usize, blocks: usize, block: usize, args: &[Arg]) -> Result<()> {
        let mut store: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::P(p) => p,
                Arg::I(i) => i as u32 as u64,
                Arg::F(f) => f.to_bits() as u64,
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = store.iter_mut().map(|v| (v as *mut u64).cast()).collect();
        let code = unsafe {
            (self.api.launch)(self.kernels[pool][kernel], blocks.max(1) as c_uint, 1, 1, block as c_uint, 1, 1, 0, std::ptr::null_mut(), ptrs.as_mut_ptr(), std::ptr::null_mut())
        };
        self.ck(code, KERNEL_NAMES[kernel])
    }

    /// Queues `y[c * n_rows + r] = row(r) . x[c]` with input and output in device memory.
    pub fn mm_dev(&self, w: &DevWeight, n_rows: usize, x: CuPtr, n_cols: usize, y: CuPtr) -> Result<()> {
        let n_in = w.n_in;
        let threads = (n_in / 16).min(256);
        let g = n_in / 16 / threads;
        if n_cols > MAX_COLS || !threads.is_power_of_two() || threads * g * 16 != n_in {
            bail!("the dense kernel cannot run {n_cols} columns of length {n_in}");
        }
        self.launch(w.pool, K_MM, n_rows, threads, &[Arg::P(w.ptr), Arg::P(x), Arg::P(y), Arg::I(n_rows as i32), Arg::I(n_in as i32), Arg::I(n_cols as i32), Arg::I(g as i32)])
    }

    /// Allocates `n` floats in `pool`.
    pub fn alloc_f32(&self, pool: usize, n: usize) -> Result<CuPtr> {
        let _device = self.call_lock.lock().unwrap();
        self.use_pool(pool)?;
        let mut ptr: CuPtr = 0;
        self.ck(unsafe { (self.api.mem_alloc)(&mut ptr, n.max(1) * 4) }, "cuMemAlloc")?;
        self.use_pool(0)?;
        Ok(ptr)
    }

    /// Copies floats to device memory, in order with the queued kernels.
    pub fn write_f32(&self, ptr: CuPtr, data: &[f32]) -> Result<()> {
        self.ck(unsafe { (self.api.htod)(ptr, data.as_ptr().cast(), data.len() * 4) }, "cuMemcpyHtoD")
    }

    /// Waits for the queued kernels and copies floats back.
    pub fn read_f32(&self, ptr: CuPtr, out: &mut [f32]) -> Result<()> {
        self.ck(unsafe { (self.api.dtoh)(out.as_mut_ptr().cast(), ptr, out.len() * 4) }, "cuMemcpyDtoH")
    }

    fn alloc_bytes(&self, bytes: &[u8]) -> Result<CuPtr> {
        let mut ptr: CuPtr = 0;
        unsafe {
            self.ck((self.api.mem_alloc)(&mut ptr, bytes.len().max(4)), "cuMemAlloc")?;
            self.ck((self.api.htod)(ptr, bytes.as_ptr().cast(), bytes.len()), "cuMemcpyHtoD")?;
        }
        Ok(ptr)
    }

    fn grow(&self, buf: &mut (CuPtr, usize), bytes: usize) -> Result<()> {
        if buf.1 < bytes {
            let cap = bytes.next_power_of_two().max(1 << 16);
            unsafe { self.ck((self.api.mem_alloc)(&mut buf.0, cap), "cuMemAlloc")? };
            buf.1 = cap;
        }
        Ok(())
    }

    pub fn upload_grids(&self) -> Result<PoolGrids> {
        let as_bytes = |t: &[u32]| t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let mut out = Vec::with_capacity(self.pools);
        for pool in 0..self.pools {
            self.use_pool(pool)?;
            out.push(DevGrids { xxs: self.alloc_bytes(&as_bytes(&crate::tables::IQ3XXS_GRID))?, s: self.alloc_bytes(&as_bytes(&crate::tables::IQ3S_GRID))? });
        }
        self.use_pool(0)?;
        Ok(out)
    }

    /// Repacks and uploads the listed experts of one layer. `gate` and `up` hold IQ3_XXS rows
    /// `{n_in, n_ff, n_expert}`, `down` holds IQ3_S rows `{n_ff, n_in, n_expert}`.
    pub fn upload_experts(&self, gate: &Tensor, up: &Tensor, down: &Tensor, experts: &[usize], n_expert: usize, pool: usize) -> Result<DevExperts> {
        if gate.ty != Ty::Iq3Xxs || up.ty != Ty::Iq3Xxs || down.ty != Ty::Iq3S {
            bail!("GPU experts need IQ3_XXS gate and up weights and IQ3_S down weights, got {:?}, {:?}, {:?}", gate.ty, up.ty, down.ty);
        }
        let (n_in, n_ff) = (gate.n_in(), down.n_in());
        let mut slot = vec![-1i32; n_expert];
        let (mut g, mut u, mut d) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &e) in experts.iter().enumerate() {
            slot[e] = i as i32;
            for r in 0..n_ff {
                pack_xxs(gate.row(e * n_ff + r), &mut g);
                pack_xxs(up.row(e * n_ff + r), &mut u);
            }
            for r in 0..n_in {
                pack_s(down.row(e * n_in + r), &mut d);
            }
        }
        let bytes = |w: &[u32]| unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w.len() * 4) };
        self.use_pool(pool)?;
        let dev = DevExperts { gate: self.alloc_bytes(bytes(&g))?, up: self.alloc_bytes(bytes(&u))?, down: self.alloc_bytes(bytes(&d))?, slot, n_in, n_ff, pool };
        self.use_pool(0)?;
        Ok(dev)
    }

    /// Device bytes one expert takes in the packed layout.
    pub fn expert_bytes(n_in: usize, n_ff: usize) -> usize {
        2 * n_ff * (n_in / 32) * 16 + n_in * (n_ff / 32) * 20
    }

    /// Runs expert jobs `(slot, column)` over the activation columns `xs` and returns one
    /// output row of `n_in` values per job. The expert weights are not applied.
    pub fn run_experts(&self, e: &DevExperts, grids: &PoolGrids, jobs: &[(i32, i32)], xs: &[f32]) -> Result<Vec<f32>> {
        let (n_in, n_ff) = (e.n_in, e.n_ff);
        let n_jobs = jobs.len();
        let mut out = vec![0.0f32; n_jobs * n_in];
        if n_jobs == 0 {
            return Ok(out);
        }
        let flat: Vec<i32> = jobs.iter().flat_map(|&(s, c)| [s, c]).collect();
        let waited = std::time::Instant::now();
        let _device = self.call_lock.lock().unwrap();
        GPU_TIME[0].fetch_add(waited.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let _busy = Busy(std::time::Instant::now(), 2);
        let mut all = self.exp_scratch.lock().unwrap();
        let s = &mut all[e.pool];
        let grids = &grids[e.pool];
        self.use_pool(e.pool)?;
        self.grow(&mut s.x, xs.len() * 4)?;
        self.grow(&mut s.job, flat.len() * 4)?;
        self.grow(&mut s.act, n_jobs * n_ff * 4)?;
        self.grow(&mut s.out, out.len() * 4)?;
        unsafe {
            self.ck((self.api.htod)(s.x.0, xs.as_ptr().cast(), xs.len() * 4), "cuMemcpyHtoD")?;
            self.ck((self.api.htod)(s.job.0, flat.as_ptr().cast(), flat.len() * 4), "cuMemcpyHtoD")?;
            let (mut gate, mut up, mut down, mut gx, mut gs) = (e.gate, e.up, e.down, grids.xxs, grids.s);
            let (mut x, mut job, mut act, mut o) = (s.x.0, s.job.0, s.act.0, s.out.0);
            let (mut nj, mut nin, mut nff) = (n_jobs as c_int, n_in as c_int, n_ff as c_int);
            macro_rules! p {
                ($v:expr) => {
                    ($v as *mut _ as *mut c_void)
                };
            }
            let mut a1: [*mut c_void; 9] = [p!(&mut gate), p!(&mut up), p!(&mut gx), p!(&mut x), p!(&mut job), p!(&mut act), p!(&mut nj), p!(&mut nin), p!(&mut nff)];
            // One block per (job, output row), one thread per eight input values.
            if n_in / 8 > 256 || n_ff / 8 > 256 || !(n_in / 8).is_power_of_two() || !(n_ff / 8).is_power_of_two() {
                bail!("expert kernels need power-of-two row lengths of at most 2048, got {n_in} and {n_ff}");
            }
            let grid1 = (n_jobs * n_ff) as c_uint;
            self.ck(
                (self.api.launch)(self.kernels[e.pool][1], grid1, 1, 1, (n_in / 8) as c_uint, 1, 1, 0, std::ptr::null_mut(), a1.as_mut_ptr(), std::ptr::null_mut()),
                "cuLaunchKernel",
            )?;
            let mut a2: [*mut c_void; 8] = [p!(&mut down), p!(&mut gs), p!(&mut act), p!(&mut job), p!(&mut o), p!(&mut nj), p!(&mut nff), p!(&mut nin)];
            let grid2 = (n_jobs * n_in) as c_uint;
            self.ck(
                (self.api.launch)(self.kernels[e.pool][2], grid2, 1, 1, (n_ff / 8) as c_uint, 1, 1, 0, std::ptr::null_mut(), a2.as_mut_ptr(), std::ptr::null_mut()),
                "cuLaunchKernel",
            )?;
            self.ck((self.api.sync)(), "cuCtxSynchronize")?;
            self.ck((self.api.dtoh)(out.as_mut_ptr().cast(), s.out.0, out.len() * 4), "cuMemcpyDtoH")?;
        }
        self.use_pool(0)?;
        Ok(out)
    }
}

/// Q8_0 or Q6_K row to five words per 16 values: sixteen signed bytes and one float scale.
fn pack_i8(ty: Ty, row: &[u8], out: &mut Vec<u32>) {
    let mut push = |q: &[i8], scale: f32| {
        for c in q.chunks_exact(4) {
            out.push(u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]));
        }
        out.push(scale.to_bits());
    };
    match ty {
        Ty::Q8_0 => {
            for blk in row.chunks_exact(34) {
                let d = crate::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let q: Vec<i8> = blk[2..34].iter().map(|&b| b as i8).collect();
                push(&q[..16], d);
                push(&q[16..], d);
            }
        }
        Ty::Q6K => {
            for blk in row.chunks_exact(210) {
                let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
                let d = crate::quant::f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for n in 0..2 {
                    let (ql, qh) = (&ql[64 * n..64 * n + 64], &qh[32 * n..32 * n + 32]);
                    let mut q = [0i8; 128];
                    for l in 0..32 {
                        q[l] = (((ql[l] & 0xf) | ((qh[l] & 3) << 4)) as i32 - 32) as i8;
                        q[l + 32] = (((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32) as i8;
                        q[l + 64] = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32) as i8;
                        q[l + 96] = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32) as i8;
                    }
                    // Value 32 * part + l uses sub-scale 2 * part + l / 16, so groups follow in order.
                    for grp in 0..8 {
                        push(&q[16 * grp..16 * grp + 16], d * (sc[8 * n + grp] as i8) as f32);
                    }
                }
            }
        }
        _ => unreachable!("pack_i8 covers Q8_0 and Q6_K"),
    }
}

/// IQ3_XXS row to four words per 32 values: indices, indices, sign bits, float scale.
fn pack_xxs(row: &[u8], out: &mut Vec<u32>) {
    for blk in row.chunks_exact(98) {
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let (qs, ss) = (&blk[2..66], &blk[66..98]);
        for ib in 0..8 {
            let w = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
            let aux = w(ss, 4 * ib);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            out.extend([w(qs, 8 * ib), w(qs, 8 * ib + 4), aux & 0x0fff_ffff, db.to_bits()]);
        }
    }
}

/// IQ3_S row to five words per 32 values: indices, indices, sign bytes, high index bits, float scale.
fn pack_s(row: &[u8], out: &mut Vec<u32>) {
    for blk in row.chunks_exact(110) {
        let d = crate::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let (qs, qh, signs, scales) = (&blk[2..66], &blk[66..74], &blk[74..106], &blk[106..110]);
        for ib in 0..8 {
            let w = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
            let sc = scales[ib / 2];
            let db = d * (1 + 2 * (if ib % 2 == 0 { sc & 0xf } else { sc >> 4 }) as i32) as f32;
            out.extend([w(qs, 8 * ib), w(qs, 8 * ib + 4), w(signs, 4 * ib), qh[ib] as u32, db.to_bits()]);
        }
    }
}

fn last_error(api: &Api) -> String {
    let Some(f) = api.last_error else { return String::new() };
    let mut buf = [0 as c_char; 512];
    unsafe {
        f(buf.as_mut_ptr(), 512);
        std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned()
    }
}
