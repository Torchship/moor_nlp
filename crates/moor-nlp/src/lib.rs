//! # moor-nlp
//!
//! A mooR native verb library holding Torchship's NPC speech matcher, an exact port of
//! `$intent_matcher` (see `nlp-core`), with the sentence-embedding rescue of `nlp-embed`.
//! Once the daemon has loaded the library (`--native-library`), a wizard binds its functions
//! to verbs of the matcher object:
//!
//! ```moo
//! set_verb_native($intent_matcher, "native_match", "moor_nlp", "match");
//! ```
//!
//! | function | MOO call | returns |
//! |---|---|---|
//! | `match` | `this:native_match(speech, profiles[, scoped[, options]])` | the result map of `:match` |
//! | `tokens` | `this:native_tokens(text)` | the token list of `:tokens` |
//! | `embed` | `this:native_embed(text)` | the line's embedding, a list of floats |
//! | `similarity` | `this:native_similarity(a, b)` | the cosine of two lines' embeddings |
//! | `status` | `this:native_status()` | a map: versions, the model's state and counters |
//! | `reload` | `this:native_reload()` | drops the built matcher; the next call re-reads `this` |
//! | `warm` | `this:native_warm(sets)` | builds the phrase tables of `sets` (`{profiles, has_menu}` pairs) in the background once the model is ready; returns how many sets were queued |
//!
//! `this` is the matcher object: its properties (`Config::PROPERTIES`) are the tables and
//! dials, re-read whenever one of them is replaced. When a slot of the matched phrase must be
//! resolved to an object in scope, `match` calls back `this:entity_labels_all(objs)` once with
//! every valid one, or, when `this` has no such verb, `this:entity_labels(o)` for each, as
//! `:resolve_entity` does.
//!
//! The semantic stage loads the model directory named by `MOOR_NLP_MODEL` on a background
//! thread at the first call, on `MOOR_NLP_DEVICE` (auto, cpu or cuda). Until it is ready, when
//! it failed, and whenever it is busy past its deadline, lines are matched lexically, exactly as
//! the MOO matcher matches them.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use moor_native_verb::{Call, Done, Obj, Result, Retained, Stop, Type, Value, native_verb_library};
use nlp_core::val::ObjRef;
use nlp_core::{Config, Env, Matcher, Outcome, Rescue, Rescuer, Scoped, VMap, Val};
use parking_lot::Mutex;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The commit the library was built from (`git describe`, "-dirty" for uncommitted changes), set by build.rs.
pub const COMMIT: &str = env!("MOOR_NLP_COMMIT");
/// That commit's date (ISO 8601), or "" when unknown.
pub const COMMIT_DATE: &str = env!("MOOR_NLP_COMMIT_DATE");

native_verb_library! {
    name: "moor_nlp",
    version: "0.1.0",
    functions: {
        "match" => nlp_match,
        "tokens" => nlp_tokens,
        "embed" => nlp_embed,
        "similarity" => nlp_similarity,
        "status" => nlp_status,
        "reload" => nlp_reload,
        "warm" => nlp_warm,
    },
}


// ---------------------------------------------------------------------------------------------
// Values across the boundary

/// Daemon values to core values and back. What the core does not model (symbols, errors,
/// flyweights, binaries, lambdas) goes in as `Opaque(i)` and comes back as the same value.
pub struct Conv<'c, 'a> {
    call: &'a Call<'c>,
    opaque: Vec<Value<'c>>,
}

impl<'c, 'a> Conv<'c, 'a> {
    pub fn new(call: &'a Call<'c>) -> Self {
        Conv { call, opaque: Vec::new() }
    }

    pub fn to_val(&mut self, v: Value<'c>) -> Result<Val> {
        Ok(match v {
            Value::Int(i) => Val::Int(i),
            Value::Float(f) => Val::Float(f),
            Value::Bool(b) => Val::Bool(b),
            Value::Obj(o) => Val::Obj(ObjRef(o.0)),
            Value::Ref(r) => match r.type_of() {
                Type::Str => Val::Str(r.as_str()?.to_string()),
                Type::List => {
                    let items = r.items()?;
                    let mut out = Vec::with_capacity(items.len());
                    for i in items {
                        out.push(self.to_val(i)?);
                    }
                    Val::List(out)
                }
                Type::Map => {
                    let entries = r.entries()?;
                    let mut out = Vec::with_capacity(entries.len());
                    for (k, x) in entries {
                        out.push((self.to_val(k)?, self.to_val(x)?));
                    }
                    Val::Map(VMap::from_pairs(out))
                }
                _ => {
                    self.opaque.push(v);
                    Val::Opaque(self.opaque.len() as u64 - 1)
                }
            },
        })
    }

    pub fn from_val(&self, v: &Val) -> Result<Value<'c>> {
        let call = self.call;
        Ok(match v {
            Val::Int(i) => Value::Int(*i),
            Val::Float(f) => Value::Float(*f),
            Val::Bool(b) => Value::Bool(*b),
            Val::Obj(o) => Value::Obj(Obj(o.0)),
            Val::Str(s) => call.str(s),
            Val::Err(m) => call.error("E_INVARG", m, None)?,
            Val::List(l) => {
                let mut items = Vec::with_capacity(l.len());
                for x in l {
                    items.push(self.from_val(x)?);
                }
                call.list(&items)
            }
            Val::Map(m) => {
                let mut entries = Vec::with_capacity(m.len());
                for (k, x) in m.iter() {
                    entries.push((self.from_val(k)?, self.from_val(x)?));
                }
                call.map(&entries)?
            }
            Val::Opaque(i) => match self.opaque.get(*i as usize) {
                Some(v) => *v,
                None => return Err(call.raise("E_INVARG", "moor_nlp: an opaque value was lost")),
            },
        })
    }
}

fn raise(call: &Call, e: &nlp_core::Error) -> Stop {
    call.raise(e.code(), &format!("moor_nlp: {}", e.message()))
}

/// A property of `obj`, or None (and nothing pending) when it cannot be read, as `o.p ! ANY`.
fn prop<'c>(call: &Call<'c>, obj: Obj, name: &str) -> Result<Option<Value<'c>>> {
    match call.property(obj, call.str(name)) {
        Ok(v) => Ok(Some(v)),
        Err(Stop::Conflict) => Err(Stop::Conflict),
        Err(Stop::Error) => {
            call.clear_error();
            Ok(None)
        }
    }
}

fn as_string(v: Option<Value<'_>>) -> Result<Option<String>> {
    match v.and_then(|v| v.as_ref()).filter(|r| r.type_of() == Type::Str) {
        Some(r) => Ok(Some(r.as_str()?.to_string())),
        None => Ok(None),
    }
}

// ---------------------------------------------------------------------------------------------
// The matcher, built from the properties of `this`

/// A property value as it was when the matcher was built, to tell cheaply whether it changed.
enum Snap {
    Missing,
    Scalar(Val),
    Ref(Retained),
}

impl Snap {
    fn of(v: Option<Value<'_>>) -> Snap {
        match v {
            None => Snap::Missing,
            Some(Value::Ref(r)) => Snap::Ref(r.retain()),
            Some(Value::Int(i)) => Snap::Scalar(Val::Int(i)),
            Some(Value::Float(f)) => Snap::Scalar(Val::Float(f)),
            Some(Value::Bool(b)) => Snap::Scalar(Val::Bool(b)),
            Some(Value::Obj(o)) => Snap::Scalar(Val::Obj(ObjRef(o.0))),
        }
    }

    fn same(&self, call: &Call<'_>, v: Option<Value<'_>>) -> bool {
        match (self, v) {
            (Snap::Missing, None) => true,
            (Snap::Ref(r), Some(Value::Ref(now))) => r.get(call).same(now),
            (Snap::Scalar(a), Some(b)) => match (a, b) {
                (Val::Int(x), Value::Int(y)) => *x == y,
                (Val::Float(x), Value::Float(y)) => x.to_bits() == y.to_bits(),
                (Val::Bool(x), Value::Bool(y)) => *x == y,
                (Val::Obj(x), Value::Obj(y)) => x.0 == y.0,
                _ => false,
            },
            _ => false,
        }
    }
}

struct Built {
    this: u64,
    snaps: Vec<Snap>,
    matcher: Arc<Matcher>,
}

static BUILT: Mutex<Option<Built>> = Mutex::new(None);
/// How many times the matcher was built from `this` (a table changed, or a reload).
static BUILDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn this_obj(call: &Call) -> Result<Obj> {
    call.this().as_obj().ok_or_else(|| call.raise("E_TYPE", "moor_nlp: this must be an object"))
}

/// The matcher for `this`: the one built before while none of its properties was replaced,
/// else a new one (whose indexes then fill as lines come).
fn matcher(call: &Call) -> Result<Arc<Matcher>> {
    let this = this_obj(call)?;
    let mut now = Vec::with_capacity(Config::PROPERTIES.len());
    for p in Config::PROPERTIES {
        now.push(prop(call, this, p)?);
    }
    if let Some(b) = BUILT.lock().as_ref() {
        if b.this == this.0 && b.snaps.iter().zip(&now).all(|(s, v)| s.same(call, *v)) {
            return Ok(b.matcher.clone());
        }
    }
    let mut conv = Conv::new(call);
    let mut m = VMap::new();
    for (p, v) in Config::PROPERTIES.iter().zip(&now) {
        if let Some(v) = v {
            m.set(p, conv.to_val(*v)?);
        }
    }
    let cfg = Config::from_map(&m).map_err(|e| raise(call, &e))?;
    let rescuer: Arc<dyn Rescuer> = semantic().clone();
    let matcher = Arc::new(Matcher::new(cfg).with_rescuer(rescuer));
    let snaps = now.iter().map(|v| Snap::of(*v)).collect();
    *BUILT.lock() = Some(Built { this: this.0, snaps, matcher: matcher.clone() });
    BUILDS.fetch_add(1, Ordering::Relaxed);
    Ok(matcher)
}

// ---------------------------------------------------------------------------------------------
// The semantic stage, loaded in the background

pub struct LazySemantic {
    cell: OnceLock<std::result::Result<nlp_embed::Semantic, String>>,
    started: AtomicBool,
}

static SEMANTIC: OnceLock<Arc<LazySemantic>> = OnceLock::new();

pub fn semantic() -> &'static Arc<LazySemantic> {
    SEMANTIC.get_or_init(|| Arc::new(LazySemantic { cell: OnceLock::new(), started: AtomicBool::new(false) }))
}

fn env_options() -> nlp_embed::Options {
    let mut o = nlp_embed::Options::default();
    if let Some(d) = std::env::var("MOOR_NLP_DEVICE").ok().and_then(|d| nlp_embed::Device::parse(&d)) {
        o.device = d;
    }
    if let Some(t) = std::env::var("MOOR_NLP_THREADS").ok().and_then(|t| t.parse().ok()) {
        o.threads = t;
    }
    if let Some(ms) = std::env::var("MOOR_NLP_DEADLINE_MS").ok().and_then(|t| t.parse().ok()) {
        o.deadline = Duration::from_millis(ms);
    }
    if let Ok(v) = std::env::var("MOOR_NLP_INT8") {
        o.int8 = v == "1";
    }
    o
}

impl LazySemantic {
    /// Start loading the model, once; returns at once.
    pub fn start(&'static self) {
        if self.started.swap(true, Ordering::SeqCst) {
            return;
        }
        // no model configured: settled at once, so status() never shows a "loading" that cannot finish
        if std::env::var_os("MOOR_NLP_MODEL").is_none() {
            let _ = self.cell.set(Err("MOOR_NLP_MODEL is not set".to_string()));
            return;
        }
        let spawned = std::thread::Builder::new().name("moor-nlp-load".into()).spawn(move || {
            let r = match std::env::var("MOOR_NLP_MODEL") {
                Err(_) => Err("MOOR_NLP_MODEL is not set".to_string()),
                Ok(dir) => {
                    let o = env_options();
                    // a panic in the runtime must not reach the daemon
                    match std::panic::catch_unwind(|| nlp_embed::Semantic::load(&dir, o)) {
                        Ok(Ok(s)) => Ok(s),
                        Ok(Err(e)) => Err(e.to_string()),
                        Err(_) => Err("the model loader panicked".to_string()),
                    }
                }
            };
            let _ = self.cell.set(r);
        });
        if spawned.is_err() {
            let _ = self.cell.set(Err("could not start the loader thread".into()));
        }
    }

    pub fn ready(&self) -> Option<&nlp_embed::Semantic> {
        self.cell.get().and_then(|r| r.as_ref().ok())
    }

    /// Wait up to `limit` for the load to finish; whether the model is ready.
    pub fn wait_ready(&'static self, limit: Duration) -> bool {
        self.start();
        let t = std::time::Instant::now();
        while self.cell.get().is_none() && t.elapsed() < limit {
            std::thread::sleep(Duration::from_millis(10));
        }
        self.ready().is_some()
    }

    fn state(&self) -> (&'static str, String) {
        match self.cell.get() {
            None if self.started.load(Ordering::SeqCst) => ("loading", String::new()),
            None => ("not started", String::new()),
            Some(Ok(_)) => ("ready", String::new()),
            Some(Err(e)) if e.starts_with("MOOR_NLP_MODEL is not set") => ("off", e.clone()),
            Some(Err(e)) => ("failed", e.clone()),
        }
    }
}

impl Rescuer for LazySemantic {
    fn rescue(&self, line: &str, full: &VMap, negated: bool, cfg: &Config) -> Option<Rescue> {
        semantic().start();
        let s = self.ready()?;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.rescue(line, full, negated, cfg)))
            .ok()
            .flatten()
    }
}

// ---------------------------------------------------------------------------------------------
// match

fn garbage(call: &Call) -> Result<Option<Obj>> {
    Ok(prop(call, Obj::number(0), "garbage")?.and_then(|v| v.as_obj()))
}

/// `$recycler:valid(o)`: an object, valid, whose parent is not `$garbage`.
fn recycler_valid(call: &Call, v: Value<'_>, garbage: Option<Obj>) -> Result<bool> {
    let Some(o) = v.as_obj() else { return Ok(false) };
    if !call.valid(o)? {
        return Ok(false);
    }
    Ok(match garbage {
        None => true,
        Some(g) => match call.parent(o) {
            Ok(p) => p != g,
            Err(Stop::Conflict) => return Err(Stop::Conflict),
            Err(Stop::Error) => {
                call.clear_error();
                true
            }
        },
    })
}

fn str_items(v: Value<'_>) -> Result<Vec<String>> {
    let mut out = Vec::new();
    if let Some(l) = v.as_ref().filter(|r| r.type_of() == Type::List) {
        for x in l.items()? {
            if let Some(s) = as_string(Some(x))? {
                out.push(s);
            }
        }
    }
    Ok(out)
}

fn read_scoped<'c>(
    call: &Call<'c>,
    conv: &mut Conv<'c, '_>,
    v: Value<'c>,
    labels: Option<&[Value<'c>]>,
) -> Result<Option<Vec<Scoped>>> {
    let Some(r) = v.as_ref().filter(|r| r.type_of() == Type::List) else { return Ok(None) };
    let g = garbage(call)?;
    let mut out = Vec::new();
    for (i, o) in r.items()?.into_iter().enumerate() {
        let valid = recycler_valid(call, o, g)?;
        let name = match o.as_obj() {
            Some(obj) => as_string(prop(call, obj, "name")?)?,
            None => None,
        };
        let labels = match labels {
            None => None,
            Some(ls) => Some(match ls.get(i) {
                Some(l) => str_items(*l)?,
                None => Vec::new(),
            }),
        };
        out.push(Scoped { obj: conv.to_val(o)?, valid, name, labels });
    }
    Ok(Some(out))
}

/// Match the call's arguments: the result, or None when the scoped objects' labels are needed.
fn run_match<'c>(call: &Call<'c>, labels: Option<&[Value<'c>]>) -> Result<Option<Done>> {
    let args = call.arg_values()?;
    if args.len() < 2 || args.len() > 4 {
        return Err(call.raise("E_ARGS", "moor_nlp: match(speech, profiles[, scoped[, options]])"));
    }
    let m = matcher(call)?;
    let mut conv = Conv::new(call);
    let speech = conv.to_val(args[0])?;
    // A test-hooks build (the harness's; never the daemon's: `status` says test_hooks) panics on this line, to
    // prove a panic in the library reaches MOO as an error and so the `:match_moo` fallback.
    #[cfg(feature = "test-hooks")]
    if matches!(&speech, Val::Str(s) if s.as_str() == "moor_nlp test panic") {
        panic!("moor_nlp test hook");
    }
    let profiles = conv.to_val(args[1])?;
    let scoped = match args.get(2) {
        Some(v) => read_scoped(call, &mut conv, *v, labels)?,
        None => None,
    };
    let options = match args.get(3) {
        Some(v) => conv.to_val(*v)?,
        None => Val::Map(VMap::new()),
    };
    let env = Env { nothing: Val::Obj(ObjRef(Obj::number(-1).0)) };
    match m.match_speech(&env, &speech, &profiles, scoped.as_deref(), &options) {
        Ok(Outcome::Done(r)) => Ok(Some(call.ret(conv.from_val(&Val::Map(r))?))),
        Ok(Outcome::NeedLabels) => Ok(None),
        Err(e) => Err(raise(call, &e)),
    }
}

/// The first element of `scoped` from `i` on that `:resolve_entity` would label.
fn next_to_label(call: &Call, scoped: &[Value<'_>], mut i: usize) -> Result<Option<usize>> {
    let g = garbage(call)?;
    while i < scoped.len() {
        if recycler_valid(call, scoped[i], g)? {
            return Ok(Some(i));
        }
        i += 1;
    }
    Ok(None)
}

/// Step 0 matches. When a slot needs the scoped objects' labels:
///
/// * if `this` has `entity_labels_all`, it is called once with every valid scoped object
///   (step 2, carrying their indexes) and must return one label list per object;
/// * else each valid one is asked `this:entity_labels(o)` in turn (step 1, carrying
///   `{index asked, labels so far}`), as `:resolve_entity` does.
///
/// Then the line is matched again with the labels.
fn nlp_match(call: &Call) -> Result<Done> {
    let scoped: Vec<Value> = if call.arg_count() >= 3 {
        match call.arg(2)?.as_ref().filter(|r| r.type_of() == Type::List) {
            Some(r) => r.items()?,
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };
    match call.step() {
        0 => {
            if let Some(done) = run_match(call, None)? {
                return Ok(done);
            }
            let this = this_obj(call)?;
            if call.responds_to(this, call.str("entity_labels_all"))? {
                let g = garbage(call)?;
                let mut idx = Vec::new();
                let mut objs = Vec::new();
                for (i, o) in scoped.iter().enumerate() {
                    if recycler_valid(call, *o, g)? {
                        idx.push(i as i64);
                        objs.push(*o);
                    }
                }
                let state = call.list_ints(&idx);
                return call.call_verb(call.this(), call.str("entity_labels_all"), call.list(&[call.list(&objs)]), 2, Some(state));
            }
            label_one(call, &scoped, Vec::new(), 0)
        }
        1 => {
            let state = call
                .state()
                .and_then(|s| s.as_ref())
                .ok_or_else(|| call.raise("E_INVARG", "moor_nlp: match lost its state"))?;
            let st = state.items()?;
            let asked = st.first().and_then(|v| v.as_int()).unwrap_or(0) as usize;
            let mut acc = match st.get(1).and_then(|v| v.as_ref()) {
                Some(r) => r.items()?,
                None => Vec::new(),
            };
            acc.resize(asked, call.list(&[]));
            acc.push(call.result().unwrap_or_else(|| call.list(&[])));
            label_one(call, &scoped, acc, asked + 1)
        }
        _ => {
            let idx = call.state().and_then(|s| s.as_ref()).map(|r| r.ints()).transpose()?.unwrap_or_default();
            let got = match call.result().and_then(|v| v.as_ref()).filter(|r| r.type_of() == Type::List) {
                Some(r) => r.items()?,
                None => return Err(call.raise("E_TYPE", "moor_nlp: entity_labels_all must return a list")),
            };
            if got.len() != idx.len() {
                return Err(call.raise("E_INVARG", "moor_nlp: entity_labels_all returned the wrong number of label lists"));
            }
            let mut acc = vec![call.list(&[]); scoped.len()];
            for (i, l) in idx.iter().zip(got) {
                if let Some(slot) = acc.get_mut(*i as usize) {
                    *slot = l;
                }
            }
            finish_labelled(call, &acc)
        }
    }
}

/// Ask the next valid object from `from` for its labels, or match when none is left.
fn label_one<'c>(call: &Call<'c>, scoped: &[Value<'c>], mut acc: Vec<Value<'c>>, from: usize) -> Result<Done> {
    match next_to_label(call, scoped, from)? {
        Some(i) => {
            acc.resize(i, call.list(&[]));
            let state = call.list(&[Value::Int(i as i64), call.list(&acc)]);
            call.call_verb(call.this(), call.str("entity_labels"), call.list(&[scoped[i]]), 1, Some(state))
        }
        None => {
            acc.resize(scoped.len(), call.list(&[]));
            finish_labelled(call, &acc)
        }
    }
}

fn finish_labelled<'c>(call: &Call<'c>, labels: &[Value<'c>]) -> Result<Done> {
    match run_match(call, Some(labels))? {
        Some(done) => Ok(done),
        None => Err(call.raise("E_INVARG", "moor_nlp: labels were fetched and are still missing")),
    }
}

// ---------------------------------------------------------------------------------------------
// The rest

fn nlp_tokens(call: &Call) -> Result<Done> {
    let m = matcher(call)?;
    let toks = match as_string(Some(call.arg(0)?))? {
        Some(s) => nlp_core::text::tokens(&m.cfg, &s),
        None => Vec::new(),
    };
    let items: Vec<Value> = toks.iter().map(|t| call.str(t)).collect();
    Ok(call.ret(call.list(&items)))
}

fn ready_semantic(call: &Call) -> Result<&'static nlp_embed::Semantic> {
    let s: &'static LazySemantic = semantic();
    s.start();
    match s.ready() {
        Some(x) => Ok(x),
        None => {
            let (st, e) = s.state();
            let sep = if e.is_empty() { "" } else { ": " };
            Err(call.raise("E_INVARG", &format!("moor_nlp: the semantic model is {st}{sep}{e}")))
        }
    }
}

fn line_vec(call: &Call, s: &nlp_embed::Semantic, text: &str) -> Result<[f32; nlp_embed::DIM]> {
    s.line_vec(text, Some(Duration::from_secs(2)))
        .map_err(|e| call.raise("E_INVARG", &format!("moor_nlp: {e}")))
}

fn nlp_embed(call: &Call) -> Result<Done> {
    let text = call.arg(0)?.str(call)?.to_string();
    let s = ready_semantic(call)?;
    let v = line_vec(call, s, &text)?;
    let f: Vec<f64> = v.iter().map(|x| *x as f64).collect();
    Ok(call.ret(call.list_floats(&f)))
}

fn nlp_similarity(call: &Call) -> Result<Done> {
    let a = call.arg(0)?.str(call)?.to_string();
    let b = call.arg(1)?.str(call)?.to_string();
    let s = ready_semantic(call)?;
    let (va, vb) = (line_vec(call, s, &a)?, line_vec(call, s, &b)?);
    Ok(call.ret(nlp_embed::cosine(&va, &vb) as f64))
}

fn nlp_status(call: &Call) -> Result<Done> {
    let s: &'static LazySemantic = semantic();
    s.start();
    let (state, err) = s.state();
    let built = BUILT.lock().as_ref().map(|b| (b.matcher.cfg.version.clone(), b.matcher.cfg.rev));
    let k = |x: &str| call.str(x);
    let mut sem = vec![
        (k("state"), k(state)),
        (k("error"), k(&err)),
        (k("model_dir"), k(&std::env::var("MOOR_NLP_MODEL").unwrap_or_default())),
    ];
    if let Some(x) = s.ready() {
        let st = &x.stats;
        let n = |a: &std::sync::atomic::AtomicU64| Value::Int(a.load(Ordering::Relaxed) as i64);
        sem.extend([
            (k("provider"), k(&x.enc.provider)),
            (k("model"), k(&x.enc.manifest.name)),
            (k("revision"), k(&x.enc.manifest.revision)),
            (k("tau"), Value::Float(x.enc.manifest.tau)),
            (k("margin"), Value::Float(x.enc.manifest.margin)),
            (k("exemplars"), Value::Int(x.exemplar_count() as i64)),
            (k("tables"), Value::Int(x.table_count() as i64)),
            (k("calls"), n(&st.calls)),
            (k("accepted"), n(&st.accepted)),
            (k("busy"), n(&st.busy)),
            (k("cold"), n(&st.cold)),
            (k("errors"), n(&st.errors)),
            (k("tables_built"), n(&st.tables_built)),
        ]);
    }
    let (ver, rev) = built.unwrap_or_default();
    let entries = vec![
        (k("library"), k(VERSION)),
        (k("commit"), k(COMMIT)),
        (k("commit_date"), k(COMMIT_DATE)),
        (k("gpu_build"), Value::Int(i64::from(cfg!(feature = "gpu")))),
        (k("matcher_version"), k(&ver)),
        (k("matcher_rev"), Value::Int(rev)),
        (k("builds"), Value::Int(BUILDS.load(Ordering::Relaxed) as i64)),
        (k("semantic"), call.map(&sem)?),
        (k("test_hooks"), Value::Int(i64::from(cfg!(feature = "test-hooks")))),
    ];
    Ok(call.ret(call.map(&entries)?))
}

/// `warm({{profiles, has_menu}, ...})`: merge each set as `match` would and build its phrase
/// table on a background thread once the model is ready, so the first line an NPC hears can
/// be rescued. Tables are keyed by their content, so a set edited later is simply a new key.
fn nlp_warm(call: &Call) -> Result<Done> {
    let m = matcher(call)?;
    let list = match call.arg(0)?.as_ref().filter(|r| r.type_of() == Type::List) {
        Some(r) => r.items()?,
        None => return Err(call.raise("E_TYPE", "moor_nlp: warm({{profiles, has_menu}, ...})")),
    };
    let mut conv = Conv::new(call);
    let mut fulls = Vec::new();
    for e in list {
        let Some(pair) = e.as_ref().filter(|r| r.type_of() == Type::List) else { continue };
        let items = pair.items()?;
        let Some(Val::Map(p)) = items.first().map(|v| conv.to_val(*v)).transpose()? else { continue };
        let has_menu = items.get(1).and_then(|v| v.as_int()).unwrap_or(0) != 0;
        fulls.push(nlp_core::index::merge_profiles(&m.cfg, &p, has_menu).map_err(|e| raise(call, &e))?);
        // the lexical index too: built here, it is a cache read on the first line
        let _ = m.index_for(fulls.last().unwrap());
    }
    let n = fulls.len() as i64;
    let cfg = (*m.cfg).clone();
    let lazy: &'static LazySemantic = semantic();
    lazy.start();
    std::thread::Builder::new()
        .name("moor-nlp-warm".into())
        .spawn(move || {
            if lazy.wait_ready(Duration::from_secs(600)) {
                if let Some(s) = lazy.ready() {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.warm(&cfg, &fulls)));
                }
            }
        })
        .map_err(|_| call.raise("E_QUOTA", "moor_nlp: could not start the warm-up thread"))?;
    Ok(call.ret(Value::Int(n)))
}

fn nlp_reload(call: &Call) -> Result<Done> {
    *BUILT.lock() = None;
    Ok(call.ret(Value::Int(1)))
}
