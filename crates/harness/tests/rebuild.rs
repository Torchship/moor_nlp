//! The tables are read again when one changes, and only then. In a test binary of its own:
//! the library's built matcher is process-wide, and other tests' worlds would rebuild it.

use harness::*;

#[test]
fn a_changed_table_is_read_again() {
    // SAFETY: before any thread of the library starts.
    unsafe { std::env::remove_var("MOOR_NLP_MODEL") };
    let w = World::new(
        load(),
        &[
            ("native_match", native("match")),
            ("native_status", native("status")),
            ("native_reload", native("reload")),
            ("call_match", moo("return this:native_match(@args);")),
        ],
    );
    let profiles = v_map(&[(
        v_str("greeting"),
        v_map(&[(v_str("phrases"), v_list(&[v_str("hello there"), v_str("good evening")]))]),
    )]);
    let line = v_str("good evening to you, friend");
    let before = w.call("call_match", &[line.clone(), profiles.clone()]).unwrap();
    let n = |w: &World| get_of(&w.call("native_status", &[]).unwrap(), "builds").unwrap().as_integer().unwrap();
    let b0 = n(&w);
    w.call("call_match", &[line.clone(), profiles.clone()]).unwrap();
    assert_eq!(n(&w), b0, "unchanged tables must not rebuild");
    // raise the threshold past the score: the same line falls below it
    w.set("threshold", v_float(0.99));
    let after = w.call("call_match", &[line.clone(), profiles.clone()]).unwrap();
    eprintln!("before {} {}, after {} {}", str_of(&before, "status"), str_of(&before, "reason"), str_of(&after, "status"), str_of(&after, "reason"));
    assert_eq!(str_of(&before, "status"), "MATCH");
    assert_ne!(str_of(&after, "status"), "MATCH");
    assert_eq!(n(&w), b0 + 1);
    w.set("threshold", v_float(0.45));
    w.call("native_reload", &[]).unwrap();
    let again = w.call("call_match", &[line, profiles]).unwrap();
    assert_eq!(str_of(&again, "status"), "MATCH");
}

