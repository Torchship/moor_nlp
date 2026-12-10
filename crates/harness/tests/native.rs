//! The built library inside the mooR kernel: every recorded `match()` call made from MOO code
//! through the native verb gives the MOO matcher's answer, labels fetched by calling back
//! `this:entity_labels`, errors raised in the caller, the tables re-read when they change.
//!
//! Build first: `cargo build --release -p moor-nlp`. The semantic stage stays off here
//! (`MOOR_NLP_MODEL` unset), so answers must equal the MOO's exactly; `tests/semantic.rs`
//! runs with the model.

use std::collections::BTreeMap;
use std::time::Instant;

use harness::*;

fn world() -> World {
    // SAFETY: before any thread of the library starts.
    unsafe { std::env::remove_var("MOOR_NLP_MODEL") };
    World::new(
        load(),
        &[
            ("native_match", native("match")),
            ("native_tokens", native("tokens")),
            ("native_status", native("status")),
            ("native_reload", native("reload")),
            ("native_embed", native("embed")),
            ("call_match", moo("return this:native_match(@args);")),
            ("count_match", moo("this.labels_asked = 0; t = ftime(); r = this:native_match(@args); return {r, this.labels_asked, ftime() - t};")),
            ("catch_match", moo("try return this:native_match(@args); except e (ANY) return {e[1], e[2]}; endtry")),
        ],
    )
}

#[test]
fn every_golden_case_through_the_kernel() {
    let mut w = world();
    let cases = jsonl("fixtures/golden/cases.jsonl");
    assert_eq!(cases.len(), 14245);
    w.add_scoped(&cases);
    let mut groups: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let (mut asked, mut native_s, mut with_entities) = (0i64, 0f64, 0);
    let t = Instant::now();
    for c in &cases {
        let out = w.call("count_match", &w.case_args(c)).unwrap_or_else(|e| panic!("{}: {e:?}", c["id"]));
        let l: Vec<Var> = out.as_list().unwrap().iter().collect();
        let got = l[0].clone();
        asked += l[1].as_integer().unwrap();
        native_s += l[2].as_float().unwrap();
        if !c["expect"]["entities"].as_object().is_none_or(|m| m.is_empty()) {
            with_entities += 1;
        }
        let g = groups.entry(c["group"].as_str().unwrap().to_string()).or_default();
        g.0 += 1;
        if let Some(d) = diff("", &c["expect"], &to_json(&got, &w.names)) {
            g.1.push(format!("{} {:?}: {d}", c["id"], c["line"].as_str().unwrap()));
        }
    }
    let el = t.elapsed();
    let mut bad = 0;
    for (name, (n, b)) in &groups {
        eprintln!("{name}: {}/{n} match", n - b.len());
        for x in b.iter().take(10) {
            eprintln!("  {x}");
        }
        bad += b.len();
    }
    eprintln!("{} tasks in {el:?} ({:?} each, task setup included)", cases.len(), el / cases.len() as u32);
    eprintln!("native step (ftime around the call in MOO): {:.3} ms each", native_s * 1000.0 / cases.len() as f64);
    eprintln!("entity_labels called back {asked} times, for {with_entities} cases with entities");
    assert_eq!(bad, 0);
    assert!(with_entities > 0 && asked > 0, "no case needed labels?");
}

#[test]
fn labels_are_asked_only_when_a_slot_needs_an_entity() {
    let mut w = world();
    let cases = jsonl("fixtures/golden/cases.jsonl");
    // a case with scope and no entities, and one whose entities were resolved
    let plain = cases.iter().find(|c| !c["scoped"].as_array().unwrap().is_empty() && c["expect"]["entities"] == serde_json::json!({})).unwrap();
    let ent = cases.iter().find(|c| c["expect"]["entities"].as_object().is_some_and(|m| !m.is_empty())).unwrap();
    w.add_scoped(&[plain.clone(), ent.clone()]);
    let asked = |c: &serde_json::Value| w.call("count_match", &w.case_args(c)).unwrap().as_list().unwrap().iter().nth(1).unwrap().as_integer().unwrap();
    assert_eq!(asked(plain), 0);
    let valid = ent["scoped"].as_array().unwrap().iter().filter(|s| s["valid"] == 1).count() as i64;
    assert!(valid < ent["scoped"].as_array().unwrap().len() as i64 || valid > 0);
    assert_eq!(asked(ent), valid, "one call per valid scoped object");
}

fn err_code(r: &Var) -> moor_var::ErrorCode {
    let first = r.as_list().and_then(|l| l.iter().next()).expect("{code, message}");
    match first.variant() {
        Variant::Err(e) => e.err_type(),
        _ => panic!("not an error: {first:?}"),
    }
}

#[test]
fn errors_raise_in_the_caller() {
    let w = world();
    let profiles = v_map(&[(v_str("greeting"), v_map(&[(v_str("phrases"), v_list(&[v_str("hello")]))]))]);
    let e = |args: &[Var]| w.call("catch_match", args).unwrap();
    // the MOO verb's own errors: a non-string line, a non-map profile set
    // as the MOO verb (checked live): a non-string line is "junk class", non-map profiles E_TYPE
    let r = e(&[v_int(5), profiles.clone()]);
    assert_eq!((str_of(&r, "status").as_str(), str_of(&r, "reason").as_str()), ("NONE", "junk class"));
    let r = e(&[v_str("hello"), v_int(3)]);
    eprintln!("non-map profiles -> {r:?}");
    assert_eq!(err_code(&r), moor_var::E_TYPE);
    let r = e(&[v_str("hello")]);
    eprintln!("one argument -> {r:?}");
    assert_eq!(err_code(&r), moor_var::E_ARGS);
    // and a good call answers
    let ok = w.call("call_match", &[v_str("hello"), profiles.clone()]).unwrap();
    assert_eq!(str_of(&ok, "intent"), "greeting");
    // non-list scope and non-map options are ignored, as in MOO
    let ok = w.call("call_match", &[v_str("hello"), profiles, v_int(7), v_int(9)]).unwrap();
    assert_eq!(str_of(&ok, "status"), "MATCH");
}

#[test]
fn tokens_and_status() {
    let w = world();
    let t = w.call("native_tokens", &[v_str("gimme 2 beers")]).unwrap();
    assert_eq!(format!("{t:?}"), format!("{:?}", v_list(&[v_str("give"), v_str("me"), v_str("2"), v_str("beer")])));
    for c in jsonl("fixtures/golden/units/tokens.jsonl") {
        let got = w.call("native_tokens", &[to_var(&c["args"][0], false)]).unwrap();
        assert_eq!(to_json(&got, &Default::default()), c["expect"], "{}", c["args"]);
    }
    let s = w.call("native_status", &[]).unwrap();
    eprintln!("status = {s:?}");
    assert_eq!(str_of(&s, "matcher_version"), "v2.0");
    // the build stamp: the commit the .so was built from (12-hex abbrev, maybe "-dirty"), never empty
    let commit = str_of(&s, "commit");
    assert!(commit != "unknown" && commit.len() >= 12, "commit stamp {commit:?}");
    assert!(commit.trim_end_matches("-dirty").chars().all(|c| c.is_ascii_hexdigit()), "commit stamp {commit:?}");
    assert_eq!(str_of(&s, "library"), env!("CARGO_PKG_VERSION"));
    let sem = get_of(&s, "semantic").unwrap();
    assert_eq!(str_of(&sem, "state"), "off");
    // embed needs the model, and says so
    let e = w.call("native_embed", &[v_str("hello")]).unwrap_err();
    eprintln!("embed without a model -> {:?}", e.error);
    assert_eq!(e.error.err_type(), moor_var::E_INVARG);
}

#[test]
fn opaque_values_come_back_unchanged() {
    let w = world();
    // a last_order entry holding a symbol and an error: carried through as they were
    let profiles = read_json("fixtures/golden/profiles/68AD405FF608.json");
    let menu = read_json("fixtures/golden/menus/6716ADE289DE.json");
    let odd = v_list(&[Var::mk_symbol(Symbol::mk("weird")), v_int(182), v_str("bottle of beer"), v_int(1)]);
    let opts = v_map(&[(v_str("menu"), to_var(&menu, true)), (v_str("last_order"), v_list(&[odd.clone()]))]);
    let r = w.call("call_match", &[v_str("another"), to_var(&profiles, false), v_list(&[]), opts]).unwrap();
    eprintln!("repeat with an odd last order -> {} {:?}", str_of(&r, "intent"), get_of(&r, "items"));
    assert_eq!(str_of(&r, "intent"), "repeat");
    assert_eq!(format!("{:?}", get_of(&r, "items").unwrap()), format!("{:?}", v_list(&[odd])));
}

#[test]
fn many_threads_share_one_matcher() {
    let mut w = world();
    let cases: Vec<_> = jsonl("fixtures/golden/cases.jsonl").into_iter().filter(|c| c["group"] == "probe" || c["group"] == "log").collect();
    w.add_scoped(&cases);
    let w = std::sync::Arc::new(w);
    let hs: Vec<_> = (0..8)
        .map(|k| {
            let (w, cases) = (w.clone(), cases.clone());
            std::thread::spawn(move || {
                let mut bad = 0;
                for c in cases.iter().skip(k).step_by(2) {
                    let got = w.call("call_match", &w.case_args(c)).unwrap();
                    bad += usize::from(diff("", &c["expect"], &to_json(&got, &w.names)).is_some());
                }
                bad
            })
        })
        .collect();
    let bad: usize = hs.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(bad, 0);
}
