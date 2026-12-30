//! Runs the whole program as a user would, on small files.

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// A fresh folder that goes away with the test (and stays to look at if that fails).
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("nzip-program-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    /// Runs nzip in the folder; its exit code and what it printed.
    fn run<S: AsRef<OsStr>>(&self, args: &[S]) -> (i32, String) {
        let o = Command::new(env!("CARGO_BIN_EXE_nzip")).args(args).current_dir(&self.0).stdin(Stdio::null()).output().unwrap();
        // no exit code: it crashed
        (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&[o.stdout, o.stderr].concat()).into_owned())
    }

    fn ok<S: AsRef<OsStr>>(&self, args: &[S]) -> String {
        let (code, text) = self.run(args);
        assert_eq!(code, 0, "{text}");
        text
    }

    /// It must fail with an error that holds `why`.
    fn fails<S: AsRef<OsStr>>(&self, args: &[S], why: &str) {
        let (code, text) = self.run(args);
        assert!(code == 1 && text.contains(why), "exit code {code}, not \"{why}\": {text}");
    }

    fn write(&self, name: &str, data: &[u8]) {
        let p = self.0.join(name);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, data).unwrap();
    }

    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }

    /// The names in the folder, sorted.
    fn names(&self) -> Vec<String> {
        let mut v: Vec<_> = fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        v.sort();
        v
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}

/// Bytes that do not pack.
fn noise(n: usize, mut x: u64) -> Vec<u8> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

/// Files and folders below `p`: path, and the bytes of a file.
fn tree(p: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
    fn walk(root: &Path, p: &Path, out: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
        for e in fs::read_dir(p).unwrap() {
            let q = e.unwrap().path();
            let rel = q.strip_prefix(root).unwrap().to_path_buf();
            if q.is_dir() {
                out.push((rel, None));
                walk(root, &q, out);
            } else {
                out.push((rel, Some(fs::read(&q).unwrap())));
            }
        }
    }
    let mut v = Vec::new();
    walk(p, p, &mut v);
    v.sort();
    v
}

/// A folder of a few kinds of files.
fn sample(d: &Dir) {
    let big = noise(5 << 20, 1);
    d.write("in/a.txt", &b"some words that repeat. ".repeat(20_000));
    d.write("in/empty", b"");
    d.write("in/sub/noise.bin", &big);
    d.write("in/sub/same.bin", &big);
    d.write("in/sub/deep/\u{e9}t\u{e9} file", b"small");
    fs::create_dir_all(d.0.join("in/none")).unwrap();
}

#[test]
fn folder_comes_back() {
    let d = Dir::new("folder");
    sample(&d);
    let want = tree(&d.0.join("in"));
    d.ok(&["a", "in"]);
    d.ok(&["t", "in.nz"]);
    let list = d.ok(&["l", "in.nz"]);
    assert!(list.contains("sub/noise.bin") && list.contains("none/") && list.contains("5 files, 3 folders"), "{list}");
    d.ok(&["x", "in.nz", "out"]);
    assert!(tree(&d.0.join("out")) == want);
    // one thread, and the same archive from any number of them
    d.ok(&["a", "-T", "1", "in", "one.nz"]);
    assert!(d.read("one.nz") == d.read("in.nz"));
    d.ok(&["x", "-T1", "in.nz", "-o", "out1"]);
    assert!(tree(&d.0.join("out1")) == want);
    // one file, and a folder
    d.ok(&["x", "in.nz", "-i", "sub/same.bin"]);
    assert!(d.read("same.bin") == d.read("in/sub/same.bin"));
    d.ok(&["x", "in.nz", "-i", "sub/deep", "-o", "some"]);
    assert!(tree(&d.0.join("some")) == tree(&d.0.join("in/sub/deep")));
    // without a command (and auto-appending .nz when omitted)
    d.ok(&["in", "auto"]);
    d.ok(&["auto.nz", "auto_out"]);
    assert!(tree(&d.0.join("auto_out")) == want);
}

#[test]
fn single_and_empty_come_back() {
    let d = Dir::new("single");
    for (name, data) in [("text", b"abc ".repeat(9000)), ("nothing", Vec::new()), ("noise", noise(100_000, 7))] {
        d.write(name, &data);
        d.ok(&["a", name]);
        fs::remove_file(d.0.join(name)).unwrap();
        d.ok(&["x", &format!("{name}.nz")]);
        assert!(d.read(name) == data, "{name}");
    }
    fs::create_dir(d.0.join("dir")).unwrap();
    d.ok(&["a", "dir"]);
    d.ok(&["l", "dir.nz"]);
    d.ok(&["x", "dir.nz", "back"]);
    assert!(tree(&d.0.join("back")).is_empty());
}

/// What must not work gives an error, changes nothing and leaves nothing behind.
#[test]
fn errors_leave_nothing() {
    let d = Dir::new("errors");
    d.write("f", b"mine");
    d.write("g.nz", b"not an archive");
    let before = tree(&d.0);
    d.fails(&["a", "f", "g.nz"], "exists");
    d.fails(&["a", "f", "g"], "exists");
    d.fails(&["a", "-f", "g.nz", "g"], "both the input and the output");
    d.fails(&["a", "-f", "g.nz", "g.nz"], "both the input and the output");
    d.fails(&["a", "missing"], "nzip:");
    d.fails(&["missing"], "no such file");
    d.fails(&["x", "g.nz"], "not an nzip archive");
    d.fails(&["a", "--wrong", "f"], "unknown option");
    d.fails(&["x", "."], "nzip:");
    assert!(tree(&d.0) == before);
    assert!(d.ok(&["--version"]).starts_with(concat!("nzip ", env!("CARGO_PKG_VERSION"), " ")));
    assert!(d.ok(&["--help"]).contains("USAGE"));
}

/// A damaged archive never crashes nzip and never gives wrong files: it is an error without
/// any output, or (a few bytes do not matter for unpacking) everything comes out right.
#[test]
fn damage_is_noticed() {
    let d = Dir::new("damage");
    d.write("in/a", &b"some words that repeat, and more. ".repeat(500));
    d.write("in/b", &noise(3000, 3));
    d.ok(&["a", "in"]);
    let z = d.read("in.nz");
    let n = z.len();
    let want = tree(&d.0.join("in"));
    const HEADER: usize = 25;
    for at in (0..HEADER).chain((HEADER..n).step_by(7)) {
        let mut bad = z.clone();
        bad[at] ^= 0x41;
        d.write("bad.nz", &bad);
        let (code, text) = d.run(&["x", "bad.nz", "out"]);
        let out = d.0.join("out");
        if code == 0 && at >= HEADER {
            assert!(tree(&out) == want, "byte {at}: wrong files");
            fs::remove_dir_all(out).unwrap();
        } else {
            assert!(code == 1 && !out.exists(), "byte {at}: exit code {code}: {text}");
        }
    }
    d.write("bad.nz", &z[..n / 2]);
    d.fails(&["x", "bad.nz", "out"], "nzip:");
    assert_eq!(d.names(), ["bad.nz", "in", "in.nz"]);
}

/// An archive made inside the folder it is of holds neither itself nor the one before it.
#[test]
fn archive_in_its_own_folder() {
    let d = Dir::new("inside");
    d.write("a", &noise(10_000, 5));
    for _ in 0..2 {
        d.ok(&["a", "-f", ".", "-o", "me.nz"]);
        assert!(d.ok(&["l", "me.nz"]).contains("1 files, 0 folders, 10000 bytes"));
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::{PermissionsExt, symlink};

    #[test]
    fn left_out_with_a_warning() {
        let d = Dir::new("left");
        d.write("in/a", b"a");
        symlink("a", d.0.join("in/link")).unwrap();
        assert!(d.ok(&["a", "in"]).contains("left out 1 symbolic link"));
        d.write("in/secret", b"b");
        fs::set_permissions(d.0.join("in/secret"), fs::Permissions::from_mode(0)).unwrap();
        if fs::File::open(d.0.join("in/secret")).is_err() {
            // (root may read everything)
            let (code, text) = d.run(&["a", "-f", "in"]);
            assert!(code == 2 && text.contains("no permission to read it: secret"), "{code} {text}");
            assert!(d.ok(&["l", "in.nz"]).contains("1 files"));
        }
        // a link's archive goes beside the link
        fs::create_dir(d.0.join("links")).unwrap();
        symlink("../in/a", d.0.join("links/l")).unwrap();
        d.ok(&["a", "links/l"]);
        assert!(d.0.join("links/l.nz").exists());
    }

    #[test]
    fn names_that_are_not_text() {
        let d = Dir::new("bytes");
        let name = OsStr::from_bytes(b"caf\xe9");
        let archive = OsStr::from_bytes(b"caf\xe9.nz");
        fs::write(d.0.join(name), b"kept").unwrap();
        d.ok(&[OsStr::new("a"), name]);
        fs::remove_file(d.0.join(name)).unwrap();
        d.ok(&[OsStr::new("x"), archive]);
        assert_eq!(fs::read(d.0.join(name)).unwrap(), b"kept");
        // inside a folder such a name cannot be kept
        d.fails(&["a", ".", "-o", "all.nz"], "not valid Unicode");
        assert_eq!(d.names().len(), 2);
    }

    #[test]
    fn devices_and_closed_pipes() {
        let d = Dir::new("pipes");
        d.fails(&["a", "/dev/zero", "-o", "z.nz"], "not a regular file");
        d.write("f", &noise(1 << 20, 9));
        // nobody reads what it prints: it goes on, and the archive is whole
        for args in [&["-h"][..], &["info"], &["a", "-pv", "f"]] {
            let (r, w) = std::io::pipe().unwrap();
            drop(r);
            let s = Command::new(env!("CARGO_BIN_EXE_nzip")).args(args).current_dir(&d.0).stdout(w.try_clone().unwrap()).stderr(w).status().unwrap();
            assert_eq!(s.code(), Some(0), "{args:?}");
        }
        d.ok(&["t", "f.nz"]);
        assert_eq!(d.names(), ["f", "f.nz"]);
    }
}
