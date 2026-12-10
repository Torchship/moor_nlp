//! A panic inside the library reaches MOO as an error the caller can catch, so the README's
//! wrapper falls back to the MOO matcher; the library keeps answering afterwards.
//!
//! Needs the test-hooks build, kept apart from the daemon's library:
//! `cargo build --release -p moor-nlp --features test-hooks --target-dir target/hooks`
//! (or `MOOR_NLP_HOOKS_SO`). Without it the test says so and passes, unless
//! `MOOR_NLP_REQUIRE_HOOKS=1` (CI sets it).

use std::path::PathBuf;
use std::sync::Arc;

use harness::*;
use moor_kernel::native_verbs::NativeVerbs;

fn hooks_library() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("MOOR_NLP_HOOKS_SO") {
        return Some(PathBuf::from(p));
    }
    let p = root().join("target/hooks/release/libmoor_nlp.so");
    p.exists().then_some(p)
}

#[test]
fn a_panic_becomes_an_error_and_the_moo_fallback_answers() {
    let Some(lib) = hooks_library() else {
        assert!(std::env::var_os("MOOR_NLP_REQUIRE_HOOKS").is_none(), "the test-hooks library is not built");
        eprintln!("skipped: build the test-hooks library (see the header of this file)");
        return;
    };
    // SAFETY: before any thread of the library starts.
    unsafe { std::env::remove_var("MOOR_NLP_MODEL") };
    let nv = Arc::new(NativeVerbs::load(&[lib]).expect("dlopen"));
    let w = World::new(
        nv,
        &[
            ("native_match", native("match")),
            ("native_status", native("status")),
            ("catch_match", moo("try return this:native_match(@args); except e (ANY) return {e[1], e[2]}; endtry")),
            // stands in for the real MOO matcher
            ("match_moo", moo(r#"return ["status" -> "NONE", "intent" -> "NONE", "reason" -> "from match_moo"];"#)),
            // the README's :match body
            (
                "match",
                moo(r#"try
  return this:native_match(@args);
except e (ANY)
  e[1] in {E_ARGS, E_TYPE} && raise(e[1], e[2]);
  return this:match_moo(@args);
endtry"#),
            ),
        ],
    );
    let s = w.call("native_status", &[]).unwrap();
    assert_eq!(format!("{:?}", get_of(&s, "test_hooks").unwrap()), format!("{:?}", v_int(1)), "not the test-hooks build");
    let profiles = v_map(&[(v_str("greeting"), v_map(&[(v_str("phrases"), v_list(&[v_str("hello")]))]))]);
    let boom = v_str("moor_nlp test panic");

    // the panic is an E_INVARG in the calling verb, with the message
    let r = w.call("catch_match", &[boom.clone(), profiles.clone()]).unwrap();
    eprintln!("panic -> {r:?}");
    let first = r.as_list().and_then(|l| l.iter().next()).expect("{code, message}");
    match first.variant() {
        Variant::Err(e) => assert_eq!(e.err_type(), moor_var::E_INVARG),
        _ => panic!("not an error: {first:?}"),
    }
    assert!(format!("{r:?}").contains("Native verb panicked: moor_nlp test hook"));

    // through :match the MOO port answers
    let r = w.call("match", &[boom, profiles.clone()]).unwrap();
    assert_eq!(str_of(&r, "reason"), "from match_moo");

    // and the library still works
    for _ in 0..3 {
        let r = w.call("match", &[v_str("hello"), profiles.clone()]).unwrap();
        assert_eq!(str_of(&r, "intent"), "greeting");
        assert_eq!(str_of(&r, "matcher"), "v2");
    }
}

/// The daemon's build has no hooks: the magic line is just speech there.
#[test]
fn the_release_library_has_no_hooks() {
    // SAFETY: before any thread of the library starts.
    unsafe { std::env::remove_var("MOOR_NLP_MODEL") };
    let w = World::new(load(), &[("native_match", native("match")), ("native_status", native("status"))]);
    let s = w.call("native_status", &[]).unwrap();
    assert_eq!(format!("{:?}", get_of(&s, "test_hooks").unwrap()), format!("{:?}", v_int(0)), "{:?} was built with test-hooks", library_path());
    let profiles = v_map(&[(v_str("greeting"), v_map(&[(v_str("phrases"), v_list(&[v_str("hello")]))]))]);
    let r = w.call("native_match", &[v_str("moor_nlp test panic"), profiles]).unwrap();
    assert_eq!(str_of(&r, "status"), "NONE");
}
