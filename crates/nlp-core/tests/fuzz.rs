//! Property tests: no input panics, results keep their shape, and the matcher is deterministic.

mod common;

use common::*;
use nlp_core::matcher::{Env, Outcome, Scoped};
use nlp_core::{Config, Matcher, Val, VMap};
use proptest::prelude::*;

const PROFILE_KEYS: [&str; 3] = ["68AD405FF608", "799FED4A2A6B", "19B38EBD610B"];

fn speech() -> impl Strategy<Value = String> {
    prop_oneof![
        ".{0,80}",
        "[a-z ']{0,60}",
        // words the matcher knows, in random order, with typos and punctuation
        proptest::collection::vec(
            prop_oneof![
                Just("beer"), Just("coffee"), Just("hello"), Just("thanks"), Just("not"), Just("don't"),
                Just("never"), Just("mind"), Just("you"), Just("two"), Just("another"), Just("how"),
                Just("much"), Just("<item>"), Just("please"), Just("idiot"), Just("great"), Just("who"),
                Just("are"), Just("work"), Just("gig"), Just("bear"), Just("cofee"), Just("same"),
                Just("again"), Just("round"), Just("and"), Just("20"), Just("9999999999999999999"),
                Just("’"), Just(","), Just("?"), Just("日本"), Just("hiya"), Just("good"), Just("morning"),
            ],
            0..14
        )
        .prop_map(|v| v.join(" ")),
    ]
}

fn run(m: &Matcher, line: &str, prof: &str, menu_key: Option<&str>, scoped: &[Scoped]) -> VMap {
    let env = Env { nothing: Val::Opaque(0) };
    let mut o = VMap::new();
    if let Some(k) = menu_key {
        o.set("menu", menu(k));
        o.set("last_order", Val::List(vec![Val::List(vec![Val::Opaque(0), Val::Int(182), Val::str("bottle of beer"), Val::Int(1)])]));
    }
    o.set("drop", Val::List(vec![Val::str("emote")]));
    o.set("debug", 1i64);
    match m.match_speech(&env, &Val::str(line), &profiles(prof), Some(scoped), &Val::Map(o)).unwrap() {
        Outcome::Done(r) => r,
        Outcome::NeedLabels => panic!("labels given"),
    }
}

fn shape(r: &VMap) {
    let status = r.get_str("status").and_then(Val::as_str).unwrap();
    assert!(["MATCH", "NONE", "AMBIGUOUS"].contains(&status));
    let intent = r.get_str("intent").and_then(Val::as_str).unwrap();
    if status != "MATCH" {
        assert_eq!(intent, "NONE");
    }
    let score = r.get_str("score").and_then(Val::as_num).unwrap();
    assert!(score.is_finite());
    let ranked = r.get_str("ranked").and_then(Val::as_list).unwrap();
    assert!(ranked.len() <= 5);
    for k in ["reason", "items", "negated", "clarify", "matcher", "version", "runner_up", "ms", "tokens"] {
        assert!(r.has_str(k), "missing {k}");
    }
    if status == "MATCH" {
        for k in ["slots", "entities", "quantity"] {
            assert!(r.has_str(k), "missing {k}");
        }
        // each mention is capped at 20, but find_items adds repeated mentions of one item
        // without a cap, exactly like the MOO ("beer 20 bear" orders 21)
        let q = r.get_str("quantity").and_then(Val::as_int).unwrap();
        assert!(q >= 1);
    }
}

fn scoped_list() -> Vec<Scoped> {
    let mk = |n: &str, l: &[&str]| Scoped {
        obj: Val::str(format!("#{n}")),
        valid: true,
        name: Some(n.into()),
        labels: Some(l.iter().map(|s| s.to_string()).collect()),
    };
    vec![
        mk("cash register", &["cash register", "cash", "register"]),
        mk("Charlotte Webb", &["Charlotte Webb", "charlotte", "webb"]),
        mk("Charlotte Ross", &["Charlotte Ross", "charlotte", "ross"]),
        Scoped { obj: Val::Opaque(0), valid: false, name: None, labels: None },
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 3000, ..ProptestConfig::default() })]

    #[test]
    fn never_panics_and_keeps_shape(line in speech(), p in 0usize..3, with_menu in any::<bool>()) {
        let menu_key = with_menu.then_some("6716ADE289DE");
        let r = run(matcher(), &line, PROFILE_KEYS[p], menu_key, &scoped_list());
        shape(&r);
    }

    #[test]
    fn deterministic(line in speech()) {
        let a = run(matcher(), &line, PROFILE_KEYS[0], Some("6716ADE289DE"), &scoped_list());
        let fresh = Matcher::new(config().clone());
        let b = run(&fresh, &line, PROFILE_KEYS[0], Some("6716ADE289DE"), &scoped_list());
        let strip = |mut m: VMap| { m.remove(&Val::str("ms")); m };
        prop_assert!(Val::Map(strip(a)).moo_eq(&Val::Map(strip(b))));
    }

    #[test]
    fn tokens_are_clean(line in ".{0,200}") {
        for t in nlp_core::text::tokens(config(), &line) {
            prop_assert!(!t.is_empty());
            prop_assert!(t.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()));
        }
    }

    #[test]
    fn lev_is_a_bounded_metric(a in "[a-zé]{0,10}", b in "[a-zé]{0,10}", d in 0i64..4) {
        // the MOO's early-exit lev is not symmetric (lev("aed","ebaa",2) = 4, the reverse 3),
        // so only identity and the bound are properties of it
        let x = nlp_core::text::lev(&a, &b, d);
        prop_assert_eq!(x == 0, a == b);
        prop_assert_eq!(nlp_core::text::lev(&a, &a, d), 0);
        prop_assert!(x <= (a.chars().count().max(b.chars().count()) as i64).max(d + 1));
    }
}

#[test]
fn needs_labels_when_a_slot_names_an_unlabelled_object() {
    let cfg = config();
    // a <slot> phrase that resolves an entity against the scope
    let mut prof = VMap::new();
    let mut p = VMap::new();
    p.set("phrases", Val::List(vec![Val::str("tell me about <thing>")]));
    p.set("speech_act", "query");
    prof.set("ask_about", Val::Map(p));
    let m = Matcher::new(cfg.clone());
    let env = Env { nothing: Val::Opaque(0) };
    let unl = vec![Scoped { obj: Val::str("#1"), valid: true, name: Some("register".into()), labels: None }];
    let o = m.match_speech(&env, &Val::str("tell me about the register"), &Val::Map(prof.clone()), Some(&unl), &Val::Map(VMap::new())).unwrap();
    assert!(matches!(o, Outcome::NeedLabels));
    let lab = vec![Scoped { labels: Some(vec!["register".into()]), ..unl[0].clone() }];
    let Outcome::Done(r) = m.match_speech(&env, &Val::str("tell me about the register"), &Val::Map(prof), Some(&lab), &Val::Map(VMap::new())).unwrap() else { panic!() };
    let e = r.get_str("entities").and_then(Val::as_map).unwrap();
    let thing = e.get_str("thing").and_then(Val::as_map).unwrap();
    assert_eq!(thing.get_str("status").and_then(Val::as_str), Some("MATCH"));
    assert!(thing.get_str("entity").unwrap().moo_eq(&Val::str("#1")));
}

#[test]
fn bad_arguments_are_errors_not_panics() {
    let m = matcher();
    let env = Env { nothing: Val::Opaque(0) };
    let e = m.match_speech(&env, &Val::str("hi"), &Val::Int(3), None, &Val::Int(0)).unwrap_err();
    assert_eq!(e.code(), "E_TYPE");
    // a non-string speech is matched as no words, like the MOO (tokens() of a non-string is {})
    let Outcome::Done(r) = m.match_speech(&env, &Val::Int(5), &profiles(PROFILE_KEYS[0]), None, &Val::Int(0)).unwrap() else { panic!() };
    assert_eq!(r.get_str("status").and_then(Val::as_str), Some("NONE"));
    // an empty profile set
    let Outcome::Done(r) = m.match_speech(&env, &Val::str("a beer"), &Val::Map(VMap::new()), None, &Val::Int(0)).unwrap() else { panic!() };
    assert_eq!(r.get_str("reason").and_then(Val::as_str), Some("junk class"));
}

#[test]
fn a_changed_dial_changes_answers() {
    // the golden comparison is sensitive to the config, not just to the code
    let mut cfg: Config = config().clone();
    cfg.threshold = 0.9;
    let m = Matcher::new(cfg);
    let cases = lines("cases.jsonl");
    let env = Env { nothing: Val::Opaque(0) };
    let mut differ = 0;
    for c in cases.iter().filter(|c| c["group"] == "probe") {
        let Outcome::Done(r) = m
            .match_speech(&env, &Val::str(c["line"].as_str().unwrap()), &profiles(c["profiles"].as_str().unwrap()), Some(&scoped(&c["scoped"])), &options(&c["options"]))
            .unwrap() else { panic!() };
        if diff("", &c["expect"], &j(&Val::Map(r))).is_some() {
            differ += 1;
        }
    }
    assert!(differ > 10, "only {differ} probe answers moved with the threshold at 0.9");
}

/// Quirks of the MOO matcher the port keeps on purpose (checked against the live MOO).
#[test]
fn moo_quirks_kept() {
    assert_eq!(nlp_core::text::lev("aed", "ebaa", 2), 4);
    assert_eq!(nlp_core::text::lev("ebaa", "aed", 2), 3);
    let r = run(matcher(), "beer 20 bear", PROFILE_KEYS[0], Some("6716ADE289DE"), &[]);
    assert_eq!(r.get_str("quantity").and_then(Val::as_int), Some(21));
}

/// Very long lines (a pasted wall of text) answer in bounded time and keep the result shape.
/// Times are printed; the bound is loose so a slow CI box passes.
#[test]
fn long_lines_stay_fast() {
    let m = matcher();
    let prof = lines("cases.jsonl").into_iter().find(|c| c["group"] == "probe").unwrap();
    let pk = prof["profiles"].as_str().unwrap().to_string();
    let mk = prof["options"]["menu"].as_str().map(str::to_string);
    let unit = "can i get a beer and a slice for my friend, rough day at the docks ";
    for n in [600usize, 4_000, 20_000, 100_000] {
        let line: String = unit.repeat(n / unit.len() + 1)[..n].to_string();
        let t = std::time::Instant::now();
        let r = run(m, &line, &pk, mk.as_deref(), &scoped_list());
        let el = t.elapsed();
        shape(&r);
        eprintln!("{n} chars: {:?} -> {:?}", el, r.get(&Val::str("status")));
        assert!(el.as_secs_f64() < 5.0, "{n} chars took {el:?}");
    }
    // one enormous word and a line of only punctuation
    for line in ["x".repeat(50_000), "!?.,".repeat(10_000)] {
        let t = std::time::Instant::now();
        let r = run(m, &line, &pk, mk.as_deref(), &scoped_list());
        shape(&r);
        assert!(t.elapsed().as_secs_f64() < 5.0);
    }
}
