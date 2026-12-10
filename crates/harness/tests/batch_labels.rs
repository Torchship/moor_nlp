//! With `this:entity_labels_all(objs)` defined, `match` asks for every scoped object's labels in
//! one call instead of one call per object, and every golden case still gives the MOO's answer.

use std::time::Instant;

use harness::*;

const ALL: &str = r#"
{objs} = args;
this.batches = this.batches + 1;
return { this:entity_labels(o) for o in (objs) };
"#;

fn world(batched: bool) -> World {
    // SAFETY: before any thread of the library starts.
    unsafe { std::env::remove_var("MOOR_NLP_MODEL") };
    let mut verbs = vec![
        ("native_match", native("match")),
        (
            "count_match",
            moo("this.labels_asked = 0; this.batches = 0; t = ftime(); r = this:native_match(@args); return {r, this.labels_asked, this.batches, ftime() - t};"),
        ),
        ("catch_match", moo("try return this:native_match(@args); except e (ANY) return {e[1], e[2]}; endtry")),
    ];
    if batched {
        verbs.push(("entity_labels_all", moo(ALL)));
    }
    World::new(load(), &verbs)
}

#[test]
fn one_callback_per_line_and_the_same_answers() {
    let cases: Vec<_> = jsonl("fixtures/golden/cases.jsonl")
        .into_iter()
        .filter(|c| !c["scoped"].as_array().unwrap().is_empty())
        .collect();
    let mut wb = world(true);
    wb.add_scoped(&cases);
    let mut ws = world(false);
    ws.add_scoped(&cases);
    let (mut asked_b, mut batches, mut asked_s, mut tb, mut ts, mut bad, mut needing) = (0i64, 0i64, 0i64, 0f64, 0f64, 0, 0);
    let t = Instant::now();
    for c in &cases {
        let out = wb.call("count_match", &wb.case_args(c)).unwrap_or_else(|e| panic!("{}: {e:?}", c["id"]));
        let l: Vec<Var> = out.as_list().unwrap().iter().collect();
        if let Some(d) = diff("", &c["expect"], &to_json(&l[0], &wb.names)) {
            bad += 1;
            if bad < 10 {
                eprintln!("{} {:?}: {d}", c["id"], c["line"]);
            }
        }
        let b = l[2].as_integer().unwrap();
        assert!(b <= 1, "{}: {b} batches", c["id"]);
        asked_b += l[1].as_integer().unwrap();
        batches += b;
        tb += l[3].as_float().unwrap();
        let out = ws.call("count_match", &ws.case_args(c)).unwrap();
        let l: Vec<Var> = out.as_list().unwrap().iter().collect();
        let a = l[1].as_integer().unwrap();
        asked_s += a;
        ts += l[3].as_float().unwrap();
        if a > 0 {
            needing += 1;
        }
    }
    eprintln!(
        "{} cases with scope in {:?}; {needing} needed labels. One by one: {asked_s} callbacks, {:.1} ms. Batched: {batches} batches ({asked_b} labels), {:.1} ms",
        cases.len(),
        t.elapsed(),
        ts * 1000.0,
        tb * 1000.0
    );
    assert_eq!(bad, 0);
    assert_eq!(batches, needing as i64, "one batch per line that needs labels");
    assert_eq!(asked_b, asked_s, "the same objects are labelled");
}

#[test]
fn a_bad_batch_answer_raises() {
    let cases = jsonl("fixtures/golden/cases.jsonl");
    let ent = cases.iter().find(|c| c["expect"]["entities"].as_object().is_some_and(|m| !m.is_empty())).unwrap().clone();
    for (body, code) in [("return 5;", moor_var::E_TYPE), ("return {{}};", moor_var::E_INVARG)] {
        // SAFETY: as above.
        unsafe { std::env::remove_var("MOOR_NLP_MODEL") };
        let mut w = World::new(
            load(),
            &[
                ("native_match", native("match")),
                ("catch_match", moo("try return this:native_match(@args); except e (ANY) return {e[1], e[2]}; endtry")),
                ("entity_labels_all", moo(body)),
            ],
        );
        w.add_scoped(std::slice::from_ref(&ent));
        let r = w.call("catch_match", &w.case_args(&ent)).unwrap();
        eprintln!("{body} -> {r:?}");
        let first = r.as_list().and_then(|l| l.iter().next()).unwrap();
        match first.variant() {
            Variant::Err(e) => assert_eq!(e.err_type(), code),
            _ => panic!("not an error: {r:?}"),
        }
    }
}
