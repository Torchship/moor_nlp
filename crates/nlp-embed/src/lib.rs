//! # nlp-embed
//!
//! The semantic stage of the speech matcher: a sentence encoder (intfloat/e5-small-v2 as ONNX,
//! on CPU or CUDA) that gives a second opinion on lines the lexical matcher left NONE or
//! AMBIGUOUS. The rule and its thresholds are the ones calibrated in `eval/REPORT.md` and kept in
//! the model's `manifest.json`:
//!
//! * every intent of the NPC's merged profile set scores the best cosine over its phrases
//!   (`<slot>` placeholders become the bare slot word);
//! * a NONE sink (the profile's own NONE phrases plus `none_exemplars.txt`) competes as an intent,
//!   and when it wins the line stays NONE;
//! * the top intent is accepted when its score is at least `tau` and `margin` above the runner-up;
//!   a side-effect intent needs `tau_side_effect` / `margin_side_effect` and a line that is not
//!   negated.
//!
//! Nothing here may stall a MOO task: the encoder is behind a lock taken with a deadline, and a
//! profile set seen for the first time is embedded on a background thread while the line stays
//! lexical.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nlp_core::matcher::{Rescue, Rescuer, hash_val};
use nlp_core::val::eq_ci;
use nlp_core::{Config, Val, VMap};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use parking_lot::{Mutex, RwLock};
use serde::Deserialize;
use tokenizers::{Tokenizer, TruncationParams};

pub const DIM: usize = 384;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("model files: {0}")]
    Files(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("onnx runtime: {0}")]
    Ort(#[from] ort::Error),
    #[error("encoder busy")]
    Busy,
}

pub type Result<T> = std::result::Result<T, Error>;

/// `models/<name>/manifest.json`, the part the runtime uses.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub name: String,
    pub revision: String,
    pub dim: usize,
    pub prefix: String,
    pub max_len: usize,
    pub tau: f64,
    pub margin: f64,
    pub tau_side_effect: f64,
    pub margin_side_effect: f64,
    #[serde(default)]
    pub files: HashMap<String, FileEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FileEntry {
    pub sha256: String,
}

/// Where to run the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// CUDA when the provider registers, else CPU
    Auto,
    /// CUDA or fail
    Cuda,
}

impl Device {
    pub fn parse(s: &str) -> Option<Device> {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Some(Device::Cpu),
            "auto" | "" => Some(Device::Auto),
            "cuda" | "gpu" => Some(Device::Cuda),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    pub device: Device,
    pub cuda_device: i32,
    pub threads: usize,
    /// the int8 model (`onnx/model_qint8_avx512_vnni.onnx`) instead of fp32; CPU only
    pub int8: bool,
    /// check the sha256 of every file named in the manifest
    pub verify: bool,
    /// how long a line may wait for the encoder before staying lexical
    pub deadline: Duration,
    /// extra intents treated as side effects (besides the matcher's `side_effect_intents`)
    pub extra_side_effects: Vec<String>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            device: Device::Auto,
            cuda_device: 0,
            threads: 4,
            int8: false,
            verify: true,
            deadline: Duration::from_millis(150),
            extra_side_effects: vec!["borrow".into(), "steal".into()],
        }
    }
}

fn sha256_file(p: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(p).map_err(|e| Error::Files(format!("{}: {e}", p.display())))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| Error::Files(e.to_string()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// A loaded sentence encoder.
pub struct Encoder {
    pub manifest: Manifest,
    pub dir: PathBuf,
    tokenizer: Tokenizer,
    session: Mutex<Session>,
    /// "cuda" or "cpu": the provider that actually took the session
    pub provider: String,
}

impl Encoder {
    pub fn load(dir: impl AsRef<Path>, opts: &Options) -> Result<Encoder> {
        let dir = dir.as_ref().to_path_buf();
        let mpath = dir.join("manifest.json");
        let manifest: Manifest = serde_json::from_str(
            &std::fs::read_to_string(&mpath).map_err(|e| Error::Files(format!("{}: {e}", mpath.display())))?,
        )
        .map_err(|e| Error::Files(format!("manifest.json: {e}")))?;
        if manifest.dim != DIM {
            return Err(Error::Files(format!("dim {} (want {DIM})", manifest.dim)));
        }
        if opts.verify {
            for (name, f) in &manifest.files {
                let got = sha256_file(&dir.join(name))?;
                if !got.eq_ignore_ascii_case(&f.sha256) {
                    return Err(Error::Files(format!("{name}: sha256 {got}, manifest says {}", f.sha256)));
                }
            }
        }
        let mut tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| Error::Tokenizer(e.to_string()))?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams { max_length: manifest.max_len, ..Default::default() }))
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        let model = if opts.int8 { dir.join("onnx/model_qint8_avx512_vnni.onnx") } else { dir.join("model.onnx") };
        let (session, provider) = Self::session(&model, opts)?;
        Ok(Encoder { manifest, dir, tokenizer, session: Mutex::new(session), provider })
    }

    fn session(model: &Path, opts: &Options) -> Result<(Session, String)> {
        let base = || -> Result<_> {
            Ok(Session::builder()?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(opts.threads.max(1))?
                .with_inter_threads(1)?)
        };
        #[cfg(feature = "cuda")]
        if opts.device != Device::Cpu && !opts.int8 {
            use ort::execution_providers::CUDAExecutionProvider;
            let ep = CUDAExecutionProvider::default().with_device_id(opts.cuda_device).build().error_on_failure();
            match base()?.with_execution_providers([ep]).and_then(|b| b.commit_from_file(model)) {
                Ok(s) => return Ok((s, "cuda".into())),
                Err(e) if opts.device == Device::Cuda => return Err(e.into()),
                Err(_) => {}
            }
        }
        if opts.device == Device::Cuda && (cfg!(not(feature = "cuda")) || opts.int8) {
            return Err(Error::Files("CUDA asked for, but this build has no CUDA provider (or int8 chosen)".into()));
        }
        Ok((base()?.commit_from_file(model)?, "cpu".into()))
    }

    /// Token ids exactly as the model sees them (prefix added, truncated).
    pub fn ids(&self, text: &str) -> Result<Vec<u32>> {
        let e = self
            .tokenizer
            .encode(format!("{}{}", self.manifest.prefix, text), true)
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(e.get_ids().to_vec())
    }

    /// L2-normalised embeddings, one per text, in batches.
    pub fn embed(&self, texts: &[&str], wait: Option<Duration>) -> Result<Vec<[f32; DIM]>> {
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(64) {
            out.extend(self.embed_batch(chunk, wait)?);
        }
        Ok(out)
    }

    fn embed_batch(&self, texts: &[&str], wait: Option<Duration>) -> Result<Vec<[f32; DIM]>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let ids: Vec<Vec<u32>> = texts.iter().map(|t| self.ids(t)).collect::<Result<_>>()?;
        let b = ids.len();
        let l = ids.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut input = vec![0i64; b * l];
        let mut mask = vec![0i64; b * l];
        for (i, row) in ids.iter().enumerate() {
            for (j, &t) in row.iter().enumerate() {
                input[i * l + j] = i64::from(t);
                mask[i * l + j] = 1;
            }
        }
        let types = vec![0i64; b * l];
        let shape = [b as i64, l as i64];
        let mut session = match wait {
            Some(d) => self.session.try_lock_for(d).ok_or(Error::Busy)?,
            None => self.session.lock(),
        };
        let outputs = session.run(ort::inputs![
            "input_ids" => Tensor::from_array((shape, input))?,
            "attention_mask" => Tensor::from_array((shape, mask.clone()))?,
            "token_type_ids" => Tensor::from_array((shape, types))?,
        ])?;
        let (oshape, h) = outputs[0].try_extract_tensor::<f32>()?;
        let d = oshape[2] as usize;
        if d != DIM || oshape[0] as usize != b || oshape[1] as usize != l {
            return Err(Error::Files(format!("unexpected output shape {oshape:?}")));
        }
        let mut res = Vec::with_capacity(b);
        for i in 0..b {
            let mut v = [0f32; DIM];
            let mut n = 0f32;
            for j in 0..l {
                if mask[i * l + j] == 1 {
                    n += 1.0;
                    let row = &h[(i * l + j) * d..(i * l + j + 1) * d];
                    for k in 0..DIM {
                        v[k] += row[k];
                    }
                }
            }
            let n = n.max(1e-9);
            let mut norm = 0f32;
            for x in v.iter_mut() {
                *x /= n;
                norm += *x * *x;
            }
            let norm = norm.sqrt().max(1e-12);
            for x in v.iter_mut() {
                *x /= norm;
            }
            res.push(v);
        }
        Ok(res)
    }
}

pub fn cosine(a: &[f32; DIM], b: &[f32; DIM]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `<item>` -> `item`, whitespace collapsed (the "word" slot mode of the evaluation).
pub fn slot_word(p: &str) -> String {
    let mut out = String::with_capacity(p.len());
    let b = p.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'<' {
            let mut j = i + 1;
            while j < b.len() && (b[j].is_ascii_lowercase() || b[j] == b'_') {
                j += 1;
            }
            if j > i + 1 && j < b.len() && b[j] == b'>' {
                out.push_str(&p[i + 1..j]);
                i = j + 1;
                continue;
            }
        }
        let c = p[i..].chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The embedded phrases of one merged profile set.
pub struct PhraseTable {
    /// intent -> [(phrase as authored, vector)], NONE excluded
    pub intents: Vec<(String, Vec<(String, [f32; DIM])>)>,
    /// the profile's own NONE phrases
    pub none: Vec<(String, [f32; DIM])>,
}

impl PhraseTable {
    pub fn build(enc: &Encoder, cfg: &Config, full: &VMap) -> Result<PhraseTable> {
        let mut texts: Vec<(String, String, String)> = Vec::new(); // (intent, authored, embedded)
        for (id, prof) in full.iter() {
            let (Some(id), Val::Map(p)) = (id.as_str(), prof) else { continue };
            let Some(Val::List(ph)) = p.get_str("phrases") else { continue };
            for x in ph {
                let Some(s) = x.as_str() else { continue };
                if cfg.drop_phrases.contains(s) {
                    continue;
                }
                texts.push((id.to_string(), s.to_string(), slot_word(s)));
            }
        }
        let refs: Vec<&str> = texts.iter().map(|t| t.2.as_str()).collect();
        let vecs = enc.embed(&refs, None)?;
        let mut intents: Vec<(String, Vec<(String, [f32; DIM])>)> = Vec::new();
        let mut none = Vec::new();
        for ((id, authored, _), v) in texts.into_iter().zip(vecs) {
            if eq_ci(&id, "NONE") {
                none.push((authored, v));
                continue;
            }
            match intents.last_mut() {
                Some((last, list)) if *last == id => list.push((authored, v)),
                _ => intents.push((id, vec![(authored, v)])),
            }
        }
        Ok(PhraseTable { intents, none })
    }

    pub fn phrase_count(&self) -> usize {
        self.intents.iter().map(|(_, p)| p.len()).sum::<usize>() + self.none.len()
    }
}

/// Counters for `status()`.
#[derive(Default, Debug)]
pub struct Stats {
    pub calls: AtomicU64,
    pub accepted: AtomicU64,
    pub busy: AtomicU64,
    pub cold: AtomicU64,
    pub errors: AtomicU64,
    pub tables_built: AtomicU64,
}

type Tables = Arc<RwLock<HashMap<u64, Arc<PhraseTable>>>>;

/// The rescuer: an encoder, the none exemplars and a cache of phrase tables.
pub struct Semantic {
    pub enc: Arc<Encoder>,
    pub opts: Options,
    exemplars: Vec<[f32; DIM]>,
    tables: Tables,
    building: Arc<Mutex<HashSet<u64>>>,
    lines: Mutex<HashMap<String, [f32; DIM]>>,
    pub stats: Arc<Stats>,
    /// build a missing table inline instead of in the background (tests, warm-up)
    pub inline_build: bool,
    max_tables: usize,
}

fn put_table(tables: &Tables, max: usize, k: u64, t: Arc<PhraseTable>) {
    let mut w = tables.write();
    if w.len() >= max && !w.contains_key(&k) {
        if let Some(&victim) = w.keys().next() {
            w.remove(&victim);
        }
    }
    w.insert(k, t);
}

impl Semantic {
    pub fn load(dir: impl AsRef<Path>, opts: Options) -> Result<Semantic> {
        let enc = Arc::new(Encoder::load(dir.as_ref(), &opts)?);
        let ex_text = std::fs::read_to_string(dir.as_ref().join("none_exemplars.txt")).unwrap_or_default();
        let ex: Vec<&str> = ex_text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let exemplars = enc.embed(&ex, None)?;
        Ok(Semantic {
            enc,
            opts,
            exemplars,
            tables: Default::default(),
            building: Default::default(),
            lines: Mutex::new(HashMap::new()),
            stats: Default::default(),
            inline_build: false,
            max_tables: 64,
        })
    }

    pub fn exemplar_count(&self) -> usize {
        self.exemplars.len()
    }

    pub fn table_count(&self) -> usize {
        self.tables.read().len()
    }

    /// The cache key of a table: its content, i.e. the merged profile set and the
    /// `.drop_phrases` that leave phrases out of it. An edited phrase or dropped phrase gives
    /// a new key, so a table is never served for content it was not built from.
    pub fn table_key(cfg: &Config, full: &VMap) -> u64 {
        let mut drop: Vec<&String> = cfg.drop_phrases.iter().collect();
        drop.sort();
        let drop = Val::List(drop.into_iter().map(|d| Val::str(d.as_str())).collect());
        hash_val(&Val::List(vec![Val::Map(full.clone()), drop]))
    }

    /// Build the tables of these merged profile sets that are not cached yet, in this thread
    /// (warm-up at startup). Returns how many were built.
    pub fn warm(&self, cfg: &Config, fulls: &[VMap]) -> Result<usize> {
        let mut n = 0;
        for full in fulls {
            if !self.tables.read().contains_key(&Self::table_key(cfg, full)) {
                self.table_now(cfg, full)?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// The phrase table of a profile set, now (building it if needed).
    pub fn table_now(&self, cfg: &Config, full: &VMap) -> Result<Arc<PhraseTable>> {
        let k = Self::table_key(cfg, full);
        if let Some(t) = self.tables.read().get(&k) {
            return Ok(t.clone());
        }
        let t = Arc::new(PhraseTable::build(&self.enc, cfg, full)?);
        self.stats.tables_built.fetch_add(1, Ordering::Relaxed);
        put_table(&self.tables, self.max_tables, k, t.clone());
        Ok(t)
    }

    /// Wait until no table is being built in the background (tests, warm-up).
    pub fn wait_idle(&self, limit: Duration) -> bool {
        let t0 = Instant::now();
        while !self.building.lock().is_empty() {
            if t0.elapsed() > limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        true
    }

    fn table(&self, cfg: &Config, full: &VMap) -> Option<Arc<PhraseTable>> {
        let k = Self::table_key(cfg, full);
        if let Some(t) = self.tables.read().get(&k) {
            return Some(t.clone());
        }
        if self.inline_build {
            return self.table_now(cfg, full).ok();
        }
        // first sight of this profile set: embed it in the background, stay lexical for now
        if self.building.lock().insert(k) {
            let (enc, cfg, full) = (self.enc.clone(), cfg.clone(), full.clone());
            let (tables, building, stats, max) =
                (self.tables.clone(), self.building.clone(), self.stats.clone(), self.max_tables);
            std::thread::Builder::new()
                .name("moor-nlp-embed".into())
                .spawn(move || {
                    match PhraseTable::build(&enc, &cfg, &full) {
                        Ok(t) => {
                            stats.tables_built.fetch_add(1, Ordering::Relaxed);
                            put_table(&tables, max, k, Arc::new(t));
                        }
                        Err(_) => {
                            stats.errors.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    building.lock().remove(&k);
                })
                .ok();
        }
        self.stats.cold.fetch_add(1, Ordering::Relaxed);
        None
    }

    pub fn line_vec(&self, line: &str, wait: Option<Duration>) -> Result<[f32; DIM]> {
        if let Some(v) = self.lines.lock().get(line) {
            return Ok(*v);
        }
        let v = self.enc.embed(&[line], wait)?[0];
        let mut c = self.lines.lock();
        if c.len() >= 4096 {
            c.clear();
        }
        c.insert(line.to_string(), v);
        Ok(v)
    }

    fn is_side_effect(&self, cfg: &Config, id: &str) -> bool {
        cfg.is_side_effect(id) || self.opts.extra_side_effects.iter().any(|x| eq_ci(x, id))
    }

    /// Score one line against a table: (intent, nearest phrase, score, runner-up score).
    pub fn nearest(&self, line_v: &[f32; DIM], table: &PhraseTable) -> (String, String, f64, f64) {
        let mut scored: Vec<(String, String, f32)> = Vec::new();
        for (id, ps) in &table.intents {
            let mut best = (-1f32, "");
            for (p, v) in ps {
                let c = cosine(line_v, v);
                if c > best.0 {
                    best = (c, p);
                }
            }
            scored.push((id.clone(), best.1.to_string(), best.0));
        }
        let mut none = (-1f32, String::from("(none exemplar)"));
        for (p, v) in &table.none {
            let c = cosine(line_v, v);
            if c > none.0 {
                none = (c, p.clone());
            }
        }
        for v in &self.exemplars {
            let c = cosine(line_v, v);
            if c > none.0 {
                none = (c, "(none exemplar)".into());
            }
        }
        scored.push(("NONE".into(), none.1, none.0));
        // highest first; a stable sort keeps intent order on ties
        scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let second = scored.get(1).map_or(-1.0, |s| s.2 as f64);
        let top = scored.swap_remove(0);
        (top.0, top.1, top.2 as f64, second)
    }

    /// The decision rule of the manifest.
    pub fn decide(&self, cfg: &Config, intent: &str, score: f64, second: f64, negated: bool) -> (bool, &'static str) {
        let m = &self.enc.manifest;
        if eq_ci(intent, "NONE") {
            return (false, "out of scope");
        }
        let (tau, margin) =
            if self.is_side_effect(cfg, intent) { (m.tau_side_effect, m.margin_side_effect) } else { (m.tau, m.margin) };
        if score < tau {
            return (false, "below threshold");
        }
        if score - second < margin {
            return (false, "too close");
        }
        if negated && self.is_side_effect(cfg, intent) {
            return (false, "negated");
        }
        (true, "accepted")
    }
}

impl Rescuer for Semantic {
    fn rescue(&self, line: &str, full: &VMap, negated: bool, cfg: &Config) -> Option<Rescue> {
        let t0 = Instant::now();
        self.stats.calls.fetch_add(1, Ordering::Relaxed);
        let table = self.table(cfg, full)?;
        let v = match self.line_vec(line, Some(self.opts.deadline)) {
            Ok(v) => v,
            Err(Error::Busy) => {
                self.stats.busy.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Err(_) => {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        let (intent, phrase, score, second) = self.nearest(&v, &table);
        let (accepted, reason) = self.decide(cfg, &intent, score, second, negated);
        if accepted {
            self.stats.accepted.fetch_add(1, Ordering::Relaxed);
        }
        Some(Rescue { intent, score, second, phrase, accepted, reason: reason.into(), ms: t0.elapsed().as_secs_f64() * 1000.0 })
    }
}
