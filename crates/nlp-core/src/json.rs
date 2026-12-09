//! JSON <-> [`Val`] with the conventions of mooR's `generate_json`, which the fixtures use:
//! objects are `"#..."` strings, `#-1` is `null`, an empty list is `[]` and an empty map `{}`,
//! a float keeps its decimal point.
//!
//! `null` is read as `Val::Opaque(0)` (the stand-in for `$nothing` in tests) and written back as
//! `null`.

use crate::val::{Val, VMap};

pub fn to_val(j: &serde_json::Value) -> Val {
    use serde_json::Value as J;
    match j {
        J::Null => Val::Opaque(0),
        J::Bool(b) => Val::Bool(*b),
        J::Number(n) => {
            if n.is_f64() {
                Val::Float(n.as_f64().unwrap())
            } else {
                Val::Int(n.as_i64().unwrap_or(0))
            }
        }
        J::String(s) => Val::Str(s.clone()),
        J::Array(a) => Val::List(a.iter().map(to_val).collect()),
        J::Object(o) => Val::Map(VMap::from_pairs(o.iter().map(|(k, v)| (Val::Str(k.clone()), to_val(v))))),
    }
}

pub fn from_val(v: &Val) -> serde_json::Value {
    use serde_json::Value as J;
    match v {
        Val::Int(i) => J::from(*i),
        Val::Float(f) => serde_json::Number::from_f64(*f).map_or(J::Null, J::Number),
        Val::Bool(b) => J::Bool(*b),
        Val::Str(s) => J::String(s.clone()),
        Val::Obj(o) => J::String(format!("#obj:{}", o.0)),
        Val::Err(e) => J::String(e.clone()),
        Val::List(l) => J::Array(l.iter().map(from_val).collect()),
        Val::Map(m) => {
            let mut o = serde_json::Map::new();
            for (k, v) in m.iter() {
                let key = match k {
                    Val::Str(s) => s.clone(),
                    other => other.literal(),
                };
                o.insert(key, from_val(v));
            }
            J::Object(o)
        }
        Val::Opaque(_) => J::Null,
    }
}
