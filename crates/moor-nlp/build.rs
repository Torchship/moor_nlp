//! Stamp the library with the commit it was built from, for `status()`.
//! `MOOR_NLP_COMMIT` in the environment wins (a build from a tarball, or a Docker build without .git);
//! otherwise `git describe`, with "-dirty" when the tree has uncommitted changes; "unknown" when neither works.
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let o = Command::new("git").args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty())
}

fn main() {
    println!("cargo:rerun-if-env-changed=MOOR_NLP_COMMIT");
    println!("cargo:rerun-if-env-changed=MOOR_NLP_COMMIT_DATE");
    let commit = std::env::var("MOOR_NLP_COMMIT")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| git(&["describe", "--always", "--dirty", "--abbrev=12", "--exclude", "*"]))
        .unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=MOOR_NLP_COMMIT={commit}");
    if let Some(dir) = git(&["rev-parse", "--absolute-git-dir"]) {
        // rebuild the stamp when HEAD moves or the index changes
        println!("cargo:rerun-if-changed={dir}/HEAD");
        println!("cargo:rerun-if-changed={dir}/index");
        if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
            println!("cargo:rerun-if-changed={dir}/{r}");
        }
    }
    // any source edit can change "-dirty"
    println!("cargo:rerun-if-changed=../../crates");
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let ts = std::env::var("MOOR_NLP_COMMIT_DATE").ok().or_else(|| git(&["log", "-1", "--format=%cI"])).unwrap_or_default();
    println!("cargo:rustc-env=MOOR_NLP_COMMIT_DATE={ts}");
}
