//! Test harness for `libmoor_nlp.so`: loads it with the mooR kernel's own loader (`dlopen`, the
//! descriptor and ABI checks the daemon makes) and runs its functions as verbs called from MOO
//! code in tasks on an in-memory database. Nothing here touches a running daemon.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use moor_common::model::{
    ObjFlag, ObjectKind, PropFlag, TaskPermissions, VerbArgsSpec, VerbFlag, WorldState, WorldStateSource,
};
use moor_common::tasks::NoopClientSession;
use moor_common::util::BitEnum;
use moor_compiler::{CompileOptions, compile};
use moor_db::{DatabaseConfig, TxDB};
use moor_kernel::native_verbs::NativeVerbs;
use moor_kernel::testing::call_verb;
use moor_kernel::vm::builtins::BuiltinRegistry;
pub use moor_var::{
    List, NOTHING, Obj, SYSTEM_OBJECT, Symbol, Var, Variant,
    program::{NativeProgram, ProgramType},
    v_float, v_int, v_list, v_map, v_obj, v_str,
};
use serde_json::Value as J;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The built library: `MOOR_NLP_SO`, else `target/release`, else `target/debug`.
pub fn library_path() -> PathBuf {
    if let Some(p) = std::env::var_os("MOOR_NLP_SO") {
        return PathBuf::from(p);
    }
    for profile in ["release", "debug"] {
        let p = root().join("target").join(profile).join("libmoor_nlp.so");
        if p.exists() {
            return p;
        }
    }
    panic!("build the library first: cargo build --release -p moor-nlp");
}

pub fn load() -> Arc<NativeVerbs> {
    Arc::new(NativeVerbs::load(&[library_path()]).expect("dlopen and descriptor check"))
}

pub fn read_json(rel: &str) -> J {
    let p = root().join(rel);
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p:?}: {e}"))).unwrap()
}

pub fn jsonl(rel: &str) -> Vec<J> {
    let p = root().join(rel);
    std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("{p:?}: {e}"))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

/// JSON to a MOO value. null is `$nothing`; with `objs`, a string `#123` is that object.
pub fn to_var(j: &J, objs: bool) -> Var {
    match j {
        J::Null => v_obj(NOTHING),
        J::Bool(b) => v_int(i64::from(*b)),
        J::Number(n) if n.is_f64() => v_float(n.as_f64().unwrap()),
        J::Number(n) => v_int(n.as_i64().unwrap()),
        J::String(s) => match s.strip_prefix('#').and_then(|n| n.parse::<i32>().ok()) {
            Some(n) if objs => v_obj(Obj::mk_id(n)),
            _ => v_str(s),
        },
        J::Array(a) => v_list(&a.iter().map(|x| to_var(x, objs)).collect::<Vec<_>>()),
        J::Object(o) => v_map(&o.iter().map(|(k, v)| (v_str(k), to_var(v, objs))).collect::<Vec<_>>()),
    }
}

/// A MOO value to JSON, the way the golden corpus records it: `$nothing` is null, an object
/// made for a fixture is that fixture's name, any other object is `#n`.
pub fn to_json(v: &Var, names: &HashMap<Obj, String>) -> J {
    match v.variant() {
        Variant::None => J::Null,
        Variant::Bool(b) => J::from(i64::from(b)),
        Variant::Int(i) => J::from(i),
        Variant::Float(f) => serde_json::Number::from_f64(f).map_or(J::Null, J::Number),
        Variant::Obj(o) if o == NOTHING => J::Null,
        Variant::Obj(o) => J::String(names.get(&o).cloned().unwrap_or_else(|| o.to_literal())),
        Variant::Str(s) => J::String(s.as_str().to_string()),
        Variant::List(l) => J::Array(l.iter().map(|x| to_json(&x, names)).collect()),
        Variant::Map(m) => J::Object(
            m.iter()
                .map(|(k, x)| (k.as_string().map(str::to_string).unwrap_or_else(|| format!("{k:?}")), to_json(&x, names)))
                .collect(),
        ),
        Variant::Sym(s) => J::String(s.as_string()),
        Variant::Err(e) => J::String(format!("{e:?}")),
        _ => J::String(format!("{v:?}")),
    }
}

/// The first difference between two JSON trees (floats to 1e-9 relative, `ms` ignored).
pub fn diff(path: &str, want: &J, got: &J) -> Option<String> {
    match (want, got) {
        (J::Object(a), J::Object(b)) => {
            for (k, av) in a {
                if k == "ms" {
                    continue;
                }
                match b.get(k) {
                    None => return Some(format!("{path}.{k}: missing (want {av})")),
                    Some(bv) => {
                        if let Some(d) = diff(&format!("{path}.{k}"), av, bv) {
                            return Some(d);
                        }
                    }
                }
            }
            b.keys().find(|k| *k != "ms" && !a.contains_key(*k)).map(|k| format!("{path}.{k}: unexpected {}", b[k]))
        }
        (J::Array(a), J::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}: length {} != {} (want {want}, got {got})", a.len(), b.len()));
            }
            a.iter().zip(b).enumerate().find_map(|(i, (x, y))| diff(&format!("{path}[{i}]"), x, y))
        }
        (J::Number(a), J::Number(b)) => {
            if a.is_f64() != b.is_f64() {
                return Some(format!("{path}: int/float {a} vs {b}"));
            }
            let (x, y) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            ((x - y).abs() > 1e-9 * x.abs().max(1.0)).then(|| format!("{path}: {x} != {y}"))
        }
        _ => (want != got).then(|| format!("{path}: want {want}, got {got}")),
    }
}

pub fn wizard() -> TaskPermissions {
    TaskPermissions::new(SYSTEM_OBJECT, BitEnum::new())
}

pub fn native(f: &str) -> ProgramType {
    ProgramType::Native(NativeProgram { library: Symbol::mk("moor_nlp"), function: Symbol::mk(f) })
}

pub fn moo(code: &str) -> ProgramType {
    ProgramType::MooR(compile(code, CompileOptions::default()).unwrap_or_else(|e| panic!("{e:?}\n{code}")))
}

pub fn rw() -> BitEnum<PropFlag> {
    BitEnum::new_with(PropFlag::Read) | PropFlag::Write
}

/// A world whose #0 is the matcher: the live tables as properties (`fixtures/config.json`),
/// `garbage`, the given verbs, and `entity_labels` reading each scoped object's `test_labels`.
pub struct World {
    pub db: TxDB,
    pub nv: Arc<NativeVerbs>,
    /// fixture object name -> the object made for it, and back
    pub objs: HashMap<String, Obj>,
    pub names: HashMap<Obj, String>,
    pub garbage: Obj,
}

pub const ENTITY_LABELS: &str = r#"
{o} = args;
this.labels_asked = this.labels_asked + 1;
return `o.test_labels ! ANY => {}';
"#;

impl World {
    pub fn new(nv: Arc<NativeVerbs>, verbs: &[(&str, ProgramType)]) -> World {
        let perms = wizard();
        let (db, _) = TxDB::try_open(None, DatabaseConfig::default()).unwrap();
        let mut tx = db.new_world_state().unwrap();
        let sys = tx.create_object(&perms, &NOTHING, &SYSTEM_OBJECT, ObjFlag::all_flags(), ObjectKind::NextObjid).unwrap();
        assert_eq!(sys, SYSTEM_OBJECT);
        let garbage = tx.create_object(&perms, &NOTHING, &sys, ObjFlag::all_flags(), ObjectKind::NextObjid).unwrap();
        let cfg = read_json("fixtures/config.json");
        let mut props: Vec<(String, Var)> = cfg.as_object().unwrap().iter().map(|(k, v)| (k.clone(), to_var(v, false))).collect();
        props.push(("garbage".into(), v_obj(garbage)));
        props.push(("labels_asked".into(), v_int(0)));
        props.push(("batches".into(), v_int(0)));
        for (k, v) in props {
            tx.define_property(&perms, &sys, &sys, Symbol::mk(&k), &sys, rw(), Some(v)).unwrap();
        }
        let mut all: Vec<(&str, ProgramType)> = vec![("entity_labels", moo(ENTITY_LABELS))];
        all.extend(verbs.iter().map(|(n, p)| (*n, p.clone())));
        for (name, program) in all {
            tx.add_verb(&perms, &sys, vec![Symbol::mk(name)], &sys, VerbFlag::rxd(), VerbArgsSpec::this_none_this(), program)
                .unwrap();
        }
        tx.commit().unwrap();
        World { db, nv, objs: HashMap::new(), names: HashMap::new(), garbage }
    }

    pub fn tx(&self) -> Box<dyn WorldState> {
        self.db.new_world_state().unwrap()
    }

    /// Make the scoped objects of the corpus: a uuid object per fixture name, with its recorded
    /// name and labels; an invalid one (valid = 0) is a child of `garbage`.
    pub fn add_scoped(&mut self, cases: &[J]) {
        let perms = wizard();
        let mut tx = self.tx();
        for c in cases {
            for s in c["scoped"].as_array().unwrap() {
                let Some(key) = s["obj"].as_str() else { continue };
                if self.objs.contains_key(key) {
                    continue;
                }
                let parent = if s["valid"].as_i64() == Some(1) { NOTHING } else { self.garbage };
                let o = tx.create_object(&perms, &parent, &SYSTEM_OBJECT, ObjFlag::all_flags(), ObjectKind::UuObjId).unwrap();
                if let Some(n) = s["name"].as_str() {
                    tx.update_property(&perms, &o, Symbol::mk("name"), &v_str(n)).unwrap();
                }
                let labels = to_var(&s["labels"], false);
                tx.define_property(&perms, &o, &o, Symbol::mk("test_labels"), &SYSTEM_OBJECT, rw(), Some(labels)).unwrap();
                self.objs.insert(key.to_string(), o);
                self.names.insert(o, key.to_string());
            }
        }
        tx.commit().unwrap();
    }

    pub fn call(&self, verb: &str, args: &[Var]) -> Result<Var, moor_common::tasks::Exception> {
        call_verb(
            self.tx(),
            Arc::new(NoopClientSession::new()),
            BuiltinRegistry::with_native_verbs(self.nv.clone()),
            verb,
            List::mk_list(args),
        )
    }

    pub fn set(&self, prop: &str, v: Var) {
        let mut tx = self.tx();
        tx.update_property(&wizard(), &SYSTEM_OBJECT, Symbol::mk(prop), &v).unwrap();
        tx.commit().unwrap();
    }

    pub fn get(&self, prop: &str) -> Var {
        let tx = self.tx();
        tx.retrieve_property(&wizard(), &SYSTEM_OBJECT, Symbol::mk(prop)).unwrap()
    }

    /// The four arguments of a recorded `match()` call.
    pub fn case_args(&self, c: &J) -> Vec<Var> {
        let profiles = read_json(&format!("fixtures/golden/profiles/{}.json", c["profiles"].as_str().unwrap()));
        let scoped: Vec<Var> = c["scoped"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| match s["obj"].as_str() {
                Some(k) => v_obj(self.objs[k]),
                None => v_obj(NOTHING),
            })
            .collect();
        let mut opts = Vec::new();
        for (k, v) in c["options"].as_object().unwrap() {
            if v.is_null() {
                continue;
            }
            let val = match k.as_str() {
                "menu" => to_var(&read_json(&format!("fixtures/golden/menus/{}.json", v.as_str().unwrap())), true),
                "last_order" => to_var(v, true),
                _ => to_var(v, false),
            };
            opts.push((v_str(k), val));
        }
        vec![v_str(c["line"].as_str().unwrap()), to_var(&profiles, false), v_list(&scoped), v_map(&opts)]
    }
}

pub fn str_of(v: &Var, key: &str) -> String {
    v.as_map()
        .and_then(|m| m.iter().find(|(k, _)| k.as_string() == Some(key)).map(|(_, x)| x))
        .and_then(|x| x.as_string().map(str::to_string))
        .unwrap_or_default()
}

pub fn get_of(v: &Var, key: &str) -> Option<Var> {
    v.as_map().and_then(|m| m.iter().find(|(k, _)| k.as_string() == Some(key)).map(|(_, x)| x))
}
