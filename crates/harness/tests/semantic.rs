//! The library with its model, inside the kernel: the model loads in the background, a line the
//! lexical matcher misses is rescued once the NPC's phrase table is built, a lexical MATCH is
//! never changed, and embed/similarity answer. Skipped (loudly) without the model files.

use std::time::{Duration, Instant};

use harness::*;

fn model() -> Option<std::path::PathBuf> {
    let d = std::env::var("MOOR_NLP_MODEL").map(Into::into).unwrap_or_else(|_| root().join("models/e5-small-v2"));
    if d.join("model.onnx").exists() {
        Some(d)
    } else {
        eprintln!("SKIPPED: no model at {} (scripts/fetch-model.sh)", d.display());
        None
    }
}

fn phlox() -> Var {
    let j = read_json("fixtures/semantic/profiles/phlox.json");
    let mut p = j["profiles"].clone();
    for (_, v) in p.as_object_mut().unwrap() {
        v.as_object_mut().unwrap().remove("source");
    }
    to_var(&p, false)
}

#[test]
fn rescue_inside_the_kernel() {
    let Some(dir) = model() else { return };
    // SAFETY: before any thread of the library starts.
    unsafe {
        std::env::set_var("MOOR_NLP_MODEL", &dir);
        if std::env::var("MOOR_NLP_DEVICE").is_err() {
            std::env::set_var("MOOR_NLP_DEVICE", "cpu");
        }
    }
    let w = World::new(
        load(),
        &[
            ("native_match", native("match")),
            ("native_status", native("status")),
            ("native_embed", native("embed")),
            ("native_similarity", native("similarity")),
            ("call_match", moo("return this:native_match(@args);")),
            ("native_warm", native("warm")),
        ],
    );
    // warm-up queued before the model is even ready: Harry's set (no menu) is built in the
    // background and his first line is already rescued
    let harry = {
        let j = read_json("fixtures/semantic/profiles/harry.json");
        let mut p = j["profiles"].clone();
        for (_, v) in p.as_object_mut().unwrap() {
            v.as_object_mut().unwrap().remove("source");
        }
        to_var(&p, false)
    };
    let queued = w.call("native_warm", &[v_list(&[v_list(&[harry.clone(), v_int(0)])])]).unwrap();
    assert_eq!(queued.as_integer(), Some(1));
    let state = |w: &World| str_of(&get_of(&w.call("native_status", &[]).unwrap(), "semantic").unwrap(), "state");
    let t = Instant::now();
    while state(&w) != "ready" {
        assert!(t.elapsed() < Duration::from_secs(120), "model never loaded: {:?}", w.call("native_status", &[]));
        assert_ne!(state(&w), "failed", "{:?}", w.call("native_status", &[]));
        std::thread::sleep(Duration::from_millis(50));
    }
    let status = w.call("native_status", &[]).unwrap();
    eprintln!("loaded in {:?}: {status:?}", t.elapsed());

    let sem_of = |w: &World| get_of(&w.call("native_status", &[]).unwrap(), "semantic").unwrap();
    let t = Instant::now();
    while get_of(&sem_of(&w), "tables").and_then(|v| v.as_integer()) != Some(1) {
        assert!(t.elapsed() < Duration::from_secs(120), "warm-up never built Harry's table");
        std::thread::sleep(Duration::from_millis(50));
    }
    let cold0 = get_of(&sem_of(&w), "cold").and_then(|v| v.as_integer()).unwrap();
    let harry_rows: Vec<_> = jsonl("fixtures/semantic/paraphrases.jsonl")
        .into_iter()
        .filter(|r| r["npc"] == "harry" && r["lexical"]["status"] != "MATCH" && r["expect"] != "NONE")
        .collect();
    let mut warm_rescued = 0;
    for r in harry_rows.iter().take(20) {
        let got = w.call("call_match", &[v_str(r["line"].as_str().unwrap()), harry.clone()]).unwrap();
        warm_rescued += usize::from(str_of(&got, "matcher") == "v2+semantic");
    }
    let cold1 = get_of(&sem_of(&w), "cold").and_then(|v| v.as_integer()).unwrap();
    eprintln!("harry after warm-up: {warm_rescued} of {} rescued, cold misses {cold0} -> {cold1}", harry_rows.len().min(20));
    assert_eq!(cold1, cold0, "a warmed set never misses cold");
    assert!(warm_rescued > 0);

    let profiles = phlox();
    // paraphrases the lexical matcher leaves NONE and the evaluation rescues for Phlox
    let rows: Vec<_> = jsonl("fixtures/semantic/paraphrases.jsonl")
        .into_iter()
        .filter(|r| r["npc"] == "phlox" && r["lexical"]["status"] != "MATCH" && r["expect"] != "NONE")
        .collect();
    let line = |s: &str| w.call("call_match", &[v_str(s), profiles.clone()]).unwrap();
    // the first line of a new profile set stays lexical while its table builds
    let first = line(rows[0]["line"].as_str().unwrap());
    eprintln!("first line: {} {}", str_of(&first, "status"), str_of(&first, "matcher"));
    let t = Instant::now();
    loop {
        let s = get_of(&w.call("native_status", &[]).unwrap(), "semantic").unwrap();
        if get_of(&s, "tables").and_then(|v| v.as_integer()) == Some(2) {
            break;
        }
        assert!(t.elapsed() < Duration::from_secs(120), "table never built");
        std::thread::sleep(Duration::from_millis(50));
    }
    let (mut rescued, mut right) = (0, 0);
    for r in &rows {
        let got = line(r["line"].as_str().unwrap());
        if str_of(&got, "matcher") == "v2+semantic" {
            rescued += 1;
            assert_eq!(str_of(&got, "status"), "MATCH");
            assert_eq!(str_of(&got, "reason"), "semantic");
            right += usize::from(str_of(&got, "intent") == r["expect"].as_str().unwrap());
        }
    }
    eprintln!("phlox: {rescued} of {} lexical misses rescued, {right} to the intended intent", rows.len());
    assert!(rescued >= 10 && right * 10 >= rescued * 9, "rescued {rescued}, right {right}");

    // a lexical MATCH is the MOO's answer, field for field
    let mut ww = World::new(load(), &[("native_match", native("match")), ("call_match", moo("return this:native_match(@args);"))]);
    let probes: Vec<_> = jsonl("fixtures/golden/cases.jsonl").into_iter().filter(|c| c["group"] == "probe").collect();
    ww.add_scoped(&probes);
    let mut kept = 0;
    for c in probes.iter().filter(|c| c["expect"]["status"] == "MATCH") {
        let got = ww.call("call_match", &ww.case_args(c)).unwrap();
        assert_eq!(diff("", &c["expect"], &to_json(&got, &ww.names)), None, "{}", c["line"]);
        kept += 1;
    }
    eprintln!("{kept} lexical MATCH probes unchanged with the model on");

    let e = w.call("native_embed", &[v_str("can i get a beer")]).unwrap();
    assert_eq!(e.as_list().unwrap().len(), 384);
    let near = w.call("native_similarity", &[v_str("can i get a beer"), v_str("pour me a pint")]).unwrap().as_float().unwrap();
    let far = w.call("native_similarity", &[v_str("can i get a beer"), v_str("where is the maglev station")]).unwrap().as_float().unwrap();
    eprintln!("similarity: beer/pint {near:.3}, beer/maglev {far:.3}");
    assert!(near > far);
}
