//! The window: shows an archive's folders and extracts from it; any other file or folder it
//! is given is packed.
//! It uses the system's own controls (GTK 3 on Linux, Win32 on Windows), loaded only when
//! it opens. The work itself is done by another nzip process (`--window`), whose progress
//! line it reads; closing that process's input stops it, and it cleans up after itself.

use crate::sys::fixed;
use std::cell::RefCell;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};

/// A struct of functions looked up by name in the system's libraries.
macro_rules! api {
    ($(fn $f:ident($($t:ty),* $(; $dots:tt)?) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Api { $($f: unsafe extern "C" fn($($t,)* $($dots)?) $(-> $r)?,)* }
        impl Api {
            /// `get` finds a function by its name (null: there is none).
            unsafe fn load(get: impl Fn(&std::ffi::CStr) -> *const c_void) -> Option<Api> {
                Some(Api { $($f: {
                    let p = get(std::ffi::CStr::from_bytes_with_nul(concat!(stringify!($f), "\0").as_bytes()).ok()?);
                    if p.is_null() {
                        return None;
                    }
                    // safety: the declarations are those of the libraries' headers
                    unsafe { std::mem::transmute(p) }
                },)* })
            }
        }
    };
}

#[cfg_attr(not(windows), path = "gui/gtk.rs")]
#[cfg_attr(windows, path = "gui/win.rs")]
mod ui;

/// A line of the list.
pub struct Row {
    pub name: String,
    pub dir: bool,
    pub size: String,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Click {
    Open,
    All,
    Selected,
    Folder,
    Up,
    Stop,
}

/// The buttons over the list (`Up` and `Stop` are elsewhere).
pub const BUTTONS: [(Click, &str); 4] = [(Click::Open, "Open file…"), (Click::Folder, "Open folder…"), (Click::All, "Extract all…"), (Click::Selected, "Extract selected…")];

/// What runs in the background, as far as it is.
#[derive(Default)]
struct Job {
    text: String,
    /// done, in 1/1000 (None: not known)
    done: Option<u32>,
    end: Option<Result<(), String>>,
    /// a read archive: its entries (path with \0 for /, folder, size) in the order of paths
    all: Vec<(String, bool, u64)>,
}

#[derive(Default)]
struct State {
    archive: PathBuf,
    all: Vec<(String, bool, u64)>,
    /// the folder shown: empty, or its path and a \0
    here: String,
    /// the rows' names and bytes
    names: Vec<(String, u64)>,
    job: Option<Arc<Mutex<Job>>>,
    /// the working process's input
    pipe: Option<ChildStdin>,
    /// an archive to show once the job is done, and what to say then
    next: PathBuf,
    say: String,
    /// what was dropped on the window
    dropped: Vec<PathBuf>,
    drag: Drag,
}

/// What is being dragged out of the window.
#[derive(Default)]
struct Drag {
    names: Vec<String>,
    #[cfg_attr(windows, allow(dead_code))]
    bytes: u64,
    /// the folder to extract it to, once known
    to: Option<PathBuf>,
    /// a temporary folder for it, and whether it is there
    temp: Option<PathBuf>,
    ready: bool,
}

thread_local!(static STATE: RefCell<State> = RefCell::default());

/// Never call the toolkit in `f`: it may call back at once.
fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    STATE.with(|s| f(&mut s.borrow_mut()))
}

/// Opens the window, on `archive` if given, until it is closed. False: there is no desktop
/// to open it on.
pub fn run(archive: Option<PathBuf>) -> bool {
    let ran = ui::run(|| match archive {
        Some(p) => open(p),
        None => show(),
    });
    end_drag();
    ran
}

/// The names and bytes of the selected rows.
fn picked() -> (Vec<String>, u64) {
    let rows = ui::selected();
    with(|s| {
        let v = rows.iter().filter_map(|&i| s.names.get(i));
        (v.clone().map(|n| n.0.clone()).collect(), v.map(|n| n.1).sum())
    })
}

/// The selected rows are being dragged. False: there is nothing to drag.
fn begin_drag() -> bool {
    end_drag();
    let (names, bytes) = picked();
    with(|s| {
        s.drag = Drag { names, bytes, ..Drag::default() };
        !s.drag.names.is_empty() && s.job.is_none()
    })
}

/// Forgets the drag and removes its temporary files (moved or copied by now).
fn end_drag() {
    if let Some(d) = with(|s| std::mem::take(&mut s.drag)).temp {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// Where the dragged items are once `drag_files` is done.
fn drag_paths() -> Vec<PathBuf> {
    with(|s| {
        let d = &mut s.drag;
        if d.temp.is_none() {
            // a new folder, for this user alone
            d.temp = (0..1000).map(|k| std::env::temp_dir().join(format!("nzip-{}-{k}", std::process::id()))).find(|p| std::fs::create_dir(p).is_ok());
            if let Some(t) = &d.temp {
                crate::sys::set_mode(t, 0o700);
            }
        }
        d.temp.iter().flat_map(|t| d.names.iter().map(|n| t.join(n))).collect()
    })
}

/// Extracts the dragged items to a temporary folder, for programs that only take files that
/// exist; `wait` lets the window go on for a moment. False: it did not work.
fn drag_files(wait: impl Fn()) -> bool {
    let paths = drag_paths();
    let (names, temp, ready) = with(|s| (s.drag.names.clone(), s.drag.temp.clone(), s.drag.ready));
    let Some(temp) = temp.filter(|_| !names.is_empty()) else { return false };
    if ready {
        return true;
    }
    if with(|s| s.job.is_some()) {
        return false;
    }
    unpack(names, &temp, true);
    while with(|s| s.job.is_some()) {
        wait();
    }
    let ready = paths.iter().all(|p| p.symlink_metadata().is_ok());
    with(|s| s.drag.ready = ready);
    if ready {
        ui::progress(if cfg!(windows) { "Extracted." } else { "Ready to drop." }, None, false);
    }
    ready
}

fn size(n: u64) -> String {
    match n {
        0..1000 => format!("{n} B"),
        1000..1_000_000 => format!("{} KB", fixed(n as u128, 1000, 1)),
        1_000_000..1_000_000_000 => format!("{} MB", fixed(n as u128, 1_000_000, 1)),
        _ => format!("{} GB", fixed(n as u128, 1_000_000_000, 2)),
    }
}

fn name(p: &Path) -> String {
    p.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

fn read_archive(p: &Path) -> io::Result<Vec<(String, bool, u64)>> {
    let r = crate::outfile::open_input(p).map(|(f, m)| crate::container::AtFile(f, m.len()))?;
    let (h, at) = crate::container::open(&r)?;
    if h.flags & crate::container::FLAG_DIR == 0 {
        return Ok(vec![(name(&crate::outfile::unpack_name(p)), false, h.total)]);
    }
    Ok(crate::archive::pick::Index::read(&r, at, &h)?.entries())
}

/// Files were dropped on the window: the next `tick` takes them, as a drop must end at once.
fn dropped(v: Vec<PathBuf>) {
    with(|s| s.dropped = v);
}

/// What is dragged was dropped on `dir`, whose program leaves the extracting to nzip.
#[cfg(not(windows))]
fn dropped_in(dir: PathBuf) {
    with(|s| s.drag.to = Some(dir).filter(|_| !s.drag.names.is_empty()));
}

/// Does what `p` is for: shows an archive, packs anything else, beside it.
fn take(p: PathBuf) {
    if crate::container::is_archive(&p) {
        return open(p);
    }
    let to = match crate::outfile::archive_name(&p) {
        Ok(to) => to,
        Err(e) => return ui::alert(&format!("{}: {e}", p.display())),
    };
    let there = to.exists();
    if !there || ui::ask(&format!("{} exists already. Replace it?", to.display())) {
        start("a", &p, &to, if there { &["-f"] } else { &[] }, &[], true);
    }
}

/// Reads and shows the archive `p`.
fn open(p: PathBuf) {
    let job = Arc::new(Mutex::new(Job { text: format!("Reading {}…", name(&p)), ..Job::default() }));
    with(|s| (s.job, s.next, s.say) = (Some(job.clone()), p.clone(), String::new()));
    let _ = crate::par::spawn("nz-open", move || {
        let r = read_archive(&p);
        let mut j = job.lock().unwrap();
        j.end = Some(match r {
            Ok(v) => {
                j.all = v;
                Ok(())
            }
            Err(e) => Err(format!("{}: {e}", p.display())),
        });
    });
    tick();
}

/// Shows the folder `here`.
fn show() {
    let (rows, place) = with(|s| {
        let here = &s.here;
        let mut found = Vec::new();
        let mut sizes = Vec::new();
        let mut i = s.all.partition_point(|e| e.0 < *here);
        while let Some((rest, e)) = s.all.get(i).and_then(|e| Some((e.0.strip_prefix(here.as_str())?, e))) {
            let own = rest.split('\0').next().unwrap_or_default();
            // the folder and all it holds
            let end = format!("{here}{own}\x01");
            let j = i + s.all[i..].partition_point(|e| e.0 < end);
            let dir = e.1 || own.len() < rest.len();
            // folders first, by name (the type `Index` sorts, too)
            found.push(((!dir, false, own.to_lowercase(), own.to_string(), String::new()), sizes.len()));
            sizes.push(s.all[i..j].iter().map(|e| e.2).sum());
            i = j.max(i + 1);
        }
        found.sort_unstable();
        s.names = found.iter().map(|f| (f.0.3.clone(), sizes[f.1])).collect();
        let rows: Vec<Row> = found.iter().map(|f| Row { name: f.0.3.replace(char::is_control, "?"), dir: !f.0.0, size: size(sizes[f.1]) }).collect();
        let place = if s.archive.as_os_str().is_empty() {
            "Drop or open anything: archives are shown, everything else is compressed.".to_string()
        } else {
            format!("{}/{}", name(&s.archive), here.replace('\0', "/"))
        };
        (rows, place)
    });
    ui::show(rows, &place);
}

/// Row `i` was double-clicked: opens it if it is a folder.
fn enter(i: usize) {
    let dir = with(|s| {
        let Some((n, _)) = s.names.get(i) else { return false };
        let p = format!("{}{n}", s.here);
        let k = s.all.partition_point(|e| e.0 < p);
        let dir = s.all.get(k).is_some_and(|e| e.1 || e.0 != p);
        if dir {
            s.here = p + "\0";
        }
        dir
    });
    if dir {
        show();
    }
}

fn click(c: Click) {
    if c == Click::Stop {
        with(|s| s.pipe = None);
        return;
    }
    if with(|s| s.job.is_some()) {
        return;
    }
    let (archive, here) = with(|s| (s.archive.clone(), s.here.clone()));
    let beside = archive.parent().unwrap_or(Path::new("")).to_path_buf();
    match c {
        Click::Open | Click::Folder => {
            let folder = c == Click::Folder;
            if let Some(p) = ui::choose(folder, if folder { "Open folder" } else { "Open file" }, &beside) {
                take(p);
            }
        }
        Click::Up => {
            with(|s| {
                let up = here.trim_end_matches('\0').rfind('\0').map_or(0, |i| i + 1);
                s.here.truncate(up);
            });
            show();
        }
        _ => {
            if archive.as_os_str().is_empty() {
                return;
            }
            let picks = if c == Click::All { Vec::new() } else { picked().0 };
            if c == Click::Selected && picks.is_empty() {
                return ui::alert("Select files or folders in the list first, or drag them out of the window.");
            }
            if let Some(dir) = ui::choose(true, "Extract into", &beside) {
                unpack(picks, &dir, false);
            }
        }
    }
}

/// Extracts `picks` of the folder shown (none: the whole archive) to `dir`: one as itself,
/// several in a folder named like the one shown, or `loose`: each as itself.
fn unpack(picks: Vec<String>, dir: &Path, loose: bool) {
    let (archive, here) = with(|s| (s.archive.clone(), s.here.clone()));
    let whole = name(&crate::outfile::unpack_name(&archive));
    let single = with(|s| s.all.len() == 1 && !s.all[0].1 && s.all[0].0 == whole);
    let into = loose && picks.len() > 1;
    let to = match &picks[..] {
        _ if into => dir.to_path_buf(),
        [p] => dir.join(p),
        [] => dir.join(whole),
        _ => dir.join(here.trim_end_matches('\0').rsplit('\0').next().filter(|n| !n.is_empty()).unwrap_or(&whole)),
    };
    let there: Vec<PathBuf> = if into { picks.iter().map(|p| dir.join(p)).collect() } else { vec![to.clone()] };
    let there: Vec<PathBuf> = there.into_iter().filter(|p| p.exists()).collect();
    if let Some(p) = there.first() {
        let what = if there.len() > 1 { format!("{} and {} more exist", p.display(), there.len() - 1) } else { format!("{} exists", p.display()) };
        let how = if there.iter().any(|p| p.is_dir()) { "Extract anyway? Files of the same name are replaced." } else { "Replace?" };
        if !ui::ask(&format!("{what} already. {how}")) {
            return;
        }
    }
    // what the process reads: the folder shown, then the picks
    let mut list = vec![here.trim_end_matches('\0').replace('\0', "/")];
    list.extend(picks.iter().map(|p| format!("{here}{p}").replace('\0', "/")));
    let mut flags = Vec::new();
    if into {
        flags.push("--into");
    }
    if into || !there.is_empty() {
        flags.push("-f");
    }
    start("x", &archive, &to, &flags, if single { &[] } else { &list }, false);
}

/// Starts a process that packs or extracts `from` to `to`.
fn start(cmd: &str, from: &Path, to: &Path, flags: &[&str], list: &[String], reopen: bool) {
    let exe = if cfg!(target_os = "linux") { "/proc/self/exe".into() } else { std::env::current_exe().unwrap_or_default() };
    let mut c = Command::new(exe);
    c.args([cmd, "--window", "-o"]).arg(to);
    c.args(flags).arg("--").arg(from).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut c, 0x0800_0000); // no console window
    let mut child = match c.spawn() {
        Ok(c) => c,
        Err(e) => return ui::alert(&format!("Cannot start nzip: {e}")),
    };
    let mut pipe = child.stdin.take();
    if let Some(p) = &mut pipe {
        // each ends in \0, and an empty one ends the list (its first may be empty)
        let mut text = if list.is_empty() { "\0".to_string() } else { list.join("\0") + "\0" };
        text.push('\0');
        let _ = p.write_all(text.as_bytes());
    }
    let job = Arc::new(Mutex::new(Job { text: "Starting…".into(), ..Job::default() }));
    with(|s| {
        (s.job, s.pipe) = (Some(job.clone()), pipe);
        s.next = if reopen { to.to_path_buf() } else { PathBuf::new() };
        s.say = format!("Done: {}", to.display());
    });
    let _ = crate::par::spawn("nz-job", move || {
        let (mut line, mut buf) = (Vec::new(), [0u8; 4096]);
        let mut err = "nzip stopped unexpectedly".to_string();
        let mut warn = String::new();
        let mut out = child.stderr.take();
        while let Some(n) = out.as_mut().and_then(|o| o.read(&mut buf).ok()).filter(|&n| n > 0) {
            for &b in &buf[..n] {
                if b != b'\r' && b != b'\n' {
                    line.push(b);
                    continue;
                }
                let s = String::from_utf8_lossy(&line).trim().to_string();
                line.clear();
                if let Some(w) = s.strip_prefix("nzip: warning: ") {
                    warn = format!("{warn}\n{w}");
                } else if let Some(e) = s.strip_prefix("nzip: ") {
                    err = e.to_string();
                } else if let Some(t) = s.strip_prefix("archiving ").or(s.strip_prefix("extracting ")) {
                    // [####....]  12.3%  sizes, speed, time left
                    let t = t.split_once(']').map_or(t, |t| t.1).trim();
                    let mut j = job.lock().unwrap();
                    j.done = t.split_once('%').and_then(|t| t.0.replace('.', "").parse().ok());
                    j.text = t.to_string();
                }
            }
        }
        // (2: done, but files it may not read are left out)
        let ok = child.wait().is_ok_and(|s| matches!(s.code(), Some(0 | 2)));
        let mut j = job.lock().unwrap();
        (j.text, j.end) = (warn, Some(if ok { Ok(()) } else { Err(err) }));
    });
    tick();
}

/// Called ten times a second: shows how far the job is, and its end.
fn tick() {
    let Some(job) = with(|s| s.job.clone()) else {
        if let Some(dir) = with(|s| s.drag.to.take()) {
            let names = with(|s| s.drag.names.clone());
            return unpack(names, &dir, true);
        }
        let mut v = with(|s| std::mem::take(&mut s.dropped));
        return match v.len() {
            0 => {}
            1 => take(v.remove(0)),
            _ => ui::alert("Drop one file or folder at a time (or a folder that holds them)."),
        };
    };
    let (text, done, end, all) = {
        let mut j = job.lock().unwrap();
        (j.text.clone(), j.done, j.end.take(), std::mem::take(&mut j.all))
    };
    let Some(end) = end else { return ui::progress(&text, Some(done), with(|s| s.pipe.is_some())) };
    // (without its pipe, a process was told to stop)
    let (next, say, work, stopped) = with(|s| {
        s.job = None;
        let work = !s.say.is_empty();
        (std::mem::take(&mut s.next), std::mem::take(&mut s.say), work, work && s.pipe.take().is_none())
    });
    match end {
        Ok(()) if work => {
            ui::progress(&say, None, false);
            if !next.as_os_str().is_empty() {
                open(next);
            }
            if !text.is_empty() {
                ui::alert(&format!("{say}\n{text}"));
            }
        }
        Ok(()) => {
            let files = all.iter().filter(|e| !e.1).count();
            let bytes = all.iter().map(|e| e.2).sum();
            with(|s| (s.archive, s.all, s.here) = (next, all, String::new()));
            show();
            ui::progress(&format!("{files} files, {} folders, {}. Drag items out to extract them.", with(|s| s.all.len()) - files, size(bytes)), None, false);
        }
        Err(_) if stopped => ui::progress("Stopped; nothing was left behind.", None, false),
        Err(e) => {
            ui::progress("", None, false);
            ui::alert(&e);
        }
    }
}

/// Whether the window may close now.
fn may_close() -> bool {
    !with(|s| s.pipe.is_some()) || ui::ask("Stop what nzip is doing and close?")
}
