//! A small model of MOO values with MOO's semantics, so the port can carry the parts of a
//! call it does not interpret (menu entries, speech acts, last orders) through unchanged and
//! compare the way MOO compares.
//!
//! MOO rules this follows (mooR `moor-var`):
//! - string equality and ordering are case-insensitive (Unicode lower-case folding, char by char);
//! - a map keeps its keys in sorted order and iterates in that order; two keys that compare
//!   equal are one key;
//! - values of different types are never equal; ordering across types is by type.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

/// An object reference, as the daemon's 64-bit handle. The core never interprets it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjRef(pub u64);

#[derive(Debug, Clone)]
pub enum Val {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Obj(ObjRef),
    Err(String),
    List(Vec<Val>),
    Map(VMap),
    /// Anything the core does not model (flyweight, binary, lambda, symbol). Carried as an
    /// opaque id the boundary layer can map back; never equal to anything but itself.
    Opaque(u64),
}

/// A MOO map: entries sorted by key, keys unique under MOO equality.
#[derive(Debug, Clone, Default)]
pub struct VMap(Vec<(Val, Val)>);

/// Compare two strings the way MOO does: case-insensitively, char by char after lower-casing.
pub fn cmp_ci(a: &str, b: &str) -> Ordering {
    if a.is_ascii() && b.is_ascii() {
        let (ab, bb) = (a.as_bytes(), b.as_bytes());
        for (x, y) in ab.iter().zip(bb.iter()) {
            match x.to_ascii_lowercase().cmp(&y.to_ascii_lowercase()) {
                Ordering::Equal => continue,
                o => return o,
            }
        }
        return ab.len().cmp(&bb.len());
    }
    let mut l = a.chars().flat_map(|c| c.to_lowercase());
    let mut r = b.chars().flat_map(|c| c.to_lowercase());
    loop {
        match (l.next(), r.next()) {
            (Some(x), Some(y)) => match x.cmp(&y) {
                Ordering::Equal => continue,
                o => return o,
            },
            (Some(_), None) => return Ordering::Greater,
            (None, Some(_)) => return Ordering::Less,
            (None, None) => return Ordering::Equal,
        }
    }
}

/// MOO `==` on two strings.
#[inline]
pub fn eq_ci(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.eq_ignore_ascii_case(b) || (!a.is_ascii() || !b.is_ascii()) && cmp_ci(a, b) == Ordering::Equal
}

/// MOO `s in list` for a list of strings: the 1-based position, or 0.
pub fn in_strs(s: &str, list: &[impl AsRef<str>]) -> usize {
    list.iter().position(|x| eq_ci(s, x.as_ref())).map_or(0, |p| p + 1)
}

/// MOO `index(subject, what)`: 1-based char position of the first case-insensitive occurrence,
/// 0 when absent; an empty `what` is found at 1.
pub fn index_ci(subject: &str, what: &str) -> usize {
    if what.is_empty() {
        return 1;
    }
    let s: Vec<char> = subject.chars().flat_map(|c| c.to_lowercase()).collect();
    let w: Vec<char> = what.chars().flat_map(|c| c.to_lowercase()).collect();
    if w.len() > s.len() {
        return 0;
    }
    // Positions are in folded chars; MOO folds the same way (a char that folds to several is
    // rare enough in this game's text to ignore the offset difference).
    (0..=s.len() - w.len())
        .find(|&i| s[i..i + w.len()] == w[..])
        .map_or(0, |i| i + 1)
}

fn type_rank(v: &Val) -> u8 {
    match v {
        Val::Int(_) => 0,
        Val::Obj(_) => 1,
        Val::Str(_) => 2,
        Val::Err(_) => 3,
        Val::List(_) => 4,
        Val::Float(_) => 9,
        Val::Map(_) => 10,
        Val::Bool(_) => 12,
        Val::Opaque(_) => 13,
    }
}

impl Val {
    pub fn str(s: impl Into<String>) -> Val {
        Val::Str(s.into())
    }
    pub fn list(v: Vec<Val>) -> Val {
        Val::List(v)
    }
    pub fn strs<S: AsRef<str>>(v: &[S]) -> Val {
        Val::List(v.iter().map(|s| Val::Str(s.as_ref().to_string())).collect())
    }

    /// MOO truthiness.
    pub fn truthy(&self) -> bool {
        match self {
            Val::Int(i) => *i != 0,
            Val::Float(f) => *f != 0.0,
            Val::Bool(b) => *b,
            Val::Str(s) => !s.is_empty(),
            Val::List(l) => !l.is_empty(),
            Val::Map(m) => !m.is_empty(),
            Val::Obj(_) | Val::Err(_) | Val::Opaque(_) => false,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Val::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_list(&self) -> Option<&[Val]> {
        match self {
            Val::List(l) => Some(l),
            _ => None,
        }
    }
    pub fn as_map(&self) -> Option<&VMap> {
        match self {
            Val::Map(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Val::Int(i) => Some(*i as f64),
            Val::Float(f) => Some(*f),
            _ => None,
        }
    }
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Val::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// MOO `x[i]` (1-based) for a list.
    pub fn index(&self, i: usize) -> Option<&Val> {
        self.as_list().and_then(|l| l.get(i.wrapping_sub(1)))
    }

    /// MOO `x[key]` for a map with a string key.
    pub fn get(&self, key: &str) -> Option<&Val> {
        self.as_map().and_then(|m| m.get_str(key))
    }

    /// MOO `toliteral()` for the value types this crate creates as keys.
    pub fn literal(&self) -> String {
        match self {
            Val::Int(i) => i.to_string(),
            Val::Float(f) => format!("{f:?}"),
            Val::Bool(b) => (if *b { "true" } else { "false" }).into(),
            Val::Str(s) => {
                let mut o = String::with_capacity(s.len() + 2);
                o.push('"');
                for c in s.chars() {
                    if c == '"' || c == '\\' {
                        o.push('\\');
                    }
                    o.push(c);
                }
                o.push('"');
                o
            }
            Val::Obj(o) => format!("#obj:{}", o.0),
            Val::Err(e) => e.clone(),
            Val::List(l) => {
                let parts: Vec<String> = l.iter().map(|v| v.literal()).collect();
                format!("{{{}}}", parts.join(", "))
            }
            Val::Map(m) => {
                let parts: Vec<String> =
                    m.iter().map(|(k, v)| format!("{} -> {}", k.literal(), v.literal())).collect();
                format!("[{}]", parts.join(", "))
            }
            Val::Opaque(o) => format!("<opaque {o}>"),
        }
    }

    /// MOO ordering (as `<`, `sort()` and map keys use it).
    pub fn moo_cmp(&self, other: &Val) -> Ordering {
        match (self, other) {
            (Val::Int(a), Val::Int(b)) => a.cmp(b),
            (Val::Float(a), Val::Float(b)) => a.partial_cmp(b).unwrap_or(Ordering::Equal),
            (Val::Bool(a), Val::Bool(b)) => a.cmp(b),
            (Val::Str(a), Val::Str(b)) => cmp_ci(a, b),
            (Val::Obj(a), Val::Obj(b)) => a.cmp(b),
            (Val::Err(a), Val::Err(b)) => a.cmp(b),
            (Val::Opaque(a), Val::Opaque(b)) => a.cmp(b),
            (Val::List(a), Val::List(b)) => {
                if a.len() != b.len() {
                    return a.len().cmp(&b.len());
                }
                for (x, y) in a.iter().zip(b.iter()) {
                    match x.moo_cmp(y) {
                        Ordering::Equal => continue,
                        o => return o,
                    }
                }
                Ordering::Equal
            }
            (Val::Map(a), Val::Map(b)) => {
                if a.len() != b.len() {
                    return a.len().cmp(&b.len());
                }
                for ((ak, av), (bk, bv)) in a.iter().zip(b.iter()) {
                    match ak.moo_cmp(bk).then_with(|| av.moo_cmp(bv)) {
                        Ordering::Equal => continue,
                        o => return o,
                    }
                }
                Ordering::Equal
            }
            _ => type_rank(self).cmp(&type_rank(other)),
        }
    }

    /// MOO `==`.
    pub fn moo_eq(&self, other: &Val) -> bool {
        match (self, other) {
            (Val::Str(a), Val::Str(b)) => eq_ci(a, b),
            (Val::List(a), Val::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.moo_eq(y))
            }
            (Val::Map(a), Val::Map(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|((ak, av), (bk, bv))| ak.moo_eq(bk) && av.moo_eq(bv))
            }
            (Val::Float(a), Val::Float(b)) => a == b,
            _ => type_rank(self) == type_rank(other) && self.moo_cmp(other) == Ordering::Equal,
        }
    }

    /// A hash consistent with `moo_eq` (strings folded), for cache keys.
    pub fn moo_hash<H: Hasher>(&self, h: &mut H) {
        type_rank(self).hash(h);
        match self {
            Val::Int(i) => i.hash(h),
            Val::Float(f) => f.to_bits().hash(h),
            Val::Bool(b) => b.hash(h),
            Val::Str(s) => {
                for c in s.chars().flat_map(|c| c.to_lowercase()) {
                    c.hash(h);
                }
                0xffu8.hash(h);
            }
            Val::Obj(o) => o.hash(h),
            Val::Err(e) => e.hash(h),
            Val::Opaque(o) => o.hash(h),
            Val::List(l) => {
                l.len().hash(h);
                for v in l {
                    v.moo_hash(h);
                }
            }
            Val::Map(m) => {
                m.len().hash(h);
                for (k, v) in m.iter() {
                    k.moo_hash(h);
                    v.moo_hash(h);
                }
            }
        }
    }
}

impl PartialEq for Val {
    fn eq(&self, other: &Self) -> bool {
        self.moo_eq(other)
    }
}

impl From<&str> for Val {
    fn from(s: &str) -> Self {
        Val::Str(s.to_string())
    }
}
impl From<String> for Val {
    fn from(s: String) -> Self {
        Val::Str(s)
    }
}
impl From<i64> for Val {
    fn from(i: i64) -> Self {
        Val::Int(i)
    }
}
impl From<f64> for Val {
    fn from(f: f64) -> Self {
        Val::Float(f)
    }
}
impl From<VMap> for Val {
    fn from(m: VMap) -> Self {
        Val::Map(m)
    }
}

impl VMap {
    pub fn new() -> Self {
        VMap(Vec::new())
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = &(Val, Val)> {
        self.0.iter()
    }
    pub fn keys(&self) -> impl Iterator<Item = &Val> {
        self.0.iter().map(|(k, _)| k)
    }
    fn find(&self, key: &Val) -> Result<usize, usize> {
        self.0.binary_search_by(|(k, _)| k.moo_cmp(key))
    }
    pub fn get(&self, key: &Val) -> Option<&Val> {
        self.find(key).ok().map(|i| &self.0[i].1)
    }
    pub fn get_str(&self, key: &str) -> Option<&Val> {
        self.0
            .binary_search_by(|(k, _)| match k {
                Val::Str(s) => cmp_ci(s, key),
                other => type_rank(other).cmp(&2),
            })
            .ok()
            .map(|i| &self.0[i].1)
    }
    pub fn has_str(&self, key: &str) -> bool {
        self.get_str(key).is_some()
    }
    /// MOO `m[key] = value`: replaces the value of an equal key (keeping the stored key).
    pub fn insert(&mut self, key: Val, value: Val) {
        match self.find(&key) {
            Ok(i) => self.0[i].1 = value,
            Err(i) => self.0.insert(i, (key, value)),
        }
    }
    pub fn set(&mut self, key: &str, value: impl Into<Val>) {
        self.insert(Val::Str(key.to_string()), value.into());
    }
    pub fn remove(&mut self, key: &Val) {
        if let Ok(i) = self.find(key) {
            self.0.remove(i);
        }
    }
    pub fn from_pairs(pairs: impl IntoIterator<Item = (Val, Val)>) -> Self {
        let mut m = VMap::new();
        for (k, v) in pairs {
            m.insert(k, v);
        }
        m
    }
}

/// Build a string-keyed MOO map literal: `vmap! { "a" => 1i64, "b" => "x" }`.
#[macro_export]
macro_rules! vmap {
    ($($k:expr => $v:expr),* $(,)?) => {{
        let mut m = $crate::val::VMap::new();
        $( m.set($k, $v); )*
        m
    }};
}

/// MOO `toint(STR)`: trimmed integer, else a float string truncated toward zero, else 0.
pub fn moo_toint(s: &str) -> i64 {
    let t = s.trim();
    if let Ok(i) = t.parse::<i64>() {
        return i;
    }
    match t.parse::<f64>() {
        Ok(f) if f.is_finite() && f >= i64::MIN as f64 && f < i64::MAX as f64 => f as i64,
        _ => 0,
    }
}

/// MOO `match(s, "^[0-9]+$")` (truthy).
#[inline]
pub fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ci_compare_and_maps() {
        assert_eq!(cmp_ci("NONE", "buy"), Ordering::Greater);
        assert_eq!(cmp_ci("job_quit", "jobs"), Ordering::Less);
        assert_eq!(cmp_ci("jobs", "jobZ"), Ordering::Less);
        assert!(eq_ci("Café", "CAFÉ"));
        let mut m = VMap::new();
        m.set("jobs", 1i64);
        m.set("job_quit", 2i64);
        m.set("jobZ", 3i64);
        m.set("job", 4i64);
        m.set("job1", 5i64);
        let keys: Vec<_> = m.keys().map(|k| k.as_str().unwrap().to_string()).collect();
        assert_eq!(keys, ["job", "job1", "job_quit", "jobs", "jobZ"]);
        m.set("JOBS", 9i64);
        assert_eq!(m.len(), 5);
        assert_eq!(m.get_str("Jobs").and_then(Val::as_int), Some(9));
        // literal keys of {id, i} sort as strings: 10 before 2
        assert_eq!(cmp_ci("{\"buy\", 10}", "{\"buy\", 2}"), Ordering::Less);
    }

    #[test]
    fn toint_like_moo() {
        assert_eq!(moo_toint("007"), 7);
        assert_eq!(moo_toint(" 12"), 12);
        assert_eq!(moo_toint("12abc"), 0);
        assert_eq!(moo_toint("1e3"), 1000);
        assert_eq!(moo_toint("99999999999999999999"), 0);
        assert_eq!(moo_toint("-3"), -3);
    }

    #[test]
    fn index_like_moo() {
        assert_eq!(index_ci("abc", ""), 1);
        assert_eq!(index_ci("", ""), 1);
        assert_eq!(index_ci("Hello", "LL"), 3);
        assert_eq!(index_ci("ab", "abc"), 0);
    }

    #[test]
    fn truthiness() {
        assert!(!Val::Int(0).truthy());
        assert!(!Val::str("").truthy());
        assert!(Val::list(vec![Val::Int(0)]).truthy());
        assert!(!Val::Map(VMap::new()).truthy());
        assert!(!Val::Obj(ObjRef(5)).truthy());
    }
}
