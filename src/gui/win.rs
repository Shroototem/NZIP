//! The window's controls in Win32.

use super::{BUTTONS, Click, Row};
use std::cell::RefCell;
use std::ffi::{OsString, c_char, c_void};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

type P = *mut c_void;
type W = *const u16;

api! {
    fn DragAcceptFiles(P, i32);
    fn DragQueryFileW(P, u32, *mut u16, u32) -> u32;
    fn DragFinish(P);
    fn GetConsoleProcessList(*mut u32, u32) -> u32;
    fn FreeConsole() -> i32;
    fn SetProcessDPIAware() -> i32;
    fn InitCommonControlsEx(*const [u32; 2]) -> i32;
    fn OleInitialize(P) -> i32;
    fn DoDragDrop(P, P, u32, *mut u32) -> i32;
    fn SHCreateStdEnumFmtEtc(u32, *const Format, *mut P) -> i32;
    fn PeekMessageW(*mut Msg, P, u32, u32, u32) -> i32;
    fn GetAsyncKeyState(i32) -> i16;
    fn CoCreateInstance(*const Guid, P, u32, *const Guid, *mut P) -> i32;
    fn CoTaskMemFree(P);
    fn SHCreateItemFromParsingName(W, P, *const Guid, *mut P) -> i32;
    fn SHGetFileInfoW(W, u32, *mut FileInfo, u32, u32) -> usize;
    fn SystemParametersInfoW(u32, u32, P, u32) -> i32;
    fn CreateFontIndirectW(*const c_void) -> P;
    fn GetDC(P) -> P;
    fn GetDeviceCaps(P, i32) -> i32;
    fn LoadCursorW(P, W) -> P;
    fn RegisterClassW(*const Class) -> u16;
    fn CreateWindowExW(u32, W, W, u32, i32, i32, i32, i32, P, P, P, P) -> P;
    fn DefWindowProcW(P, u32, usize, isize) -> isize;
    fn SendMessageW(P, u32, usize, isize) -> isize;
    fn SetWindowTextW(P, W) -> i32;
    fn EnableWindow(P, i32) -> i32;
    fn ShowWindow(P, i32) -> i32;
    fn MoveWindow(P, i32, i32, i32, i32, i32) -> i32;
    fn GetClientRect(P, *mut [i32; 4]) -> i32;
    fn SetTimer(P, usize, u32, P) -> usize;
    fn MessageBoxW(P, W, W, u32) -> i32;
    fn GetMessageW(*mut Msg, P, u32, u32) -> i32;
    fn IsDialogMessageW(P, *mut Msg) -> i32;
    fn TranslateMessage(*const Msg) -> i32;
    fn DispatchMessageW(*const Msg) -> isize;
    fn DestroyWindow(P) -> i32;
    fn PostQuitMessage(i32);
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalAlloc(flags: u32, size: usize) -> *mut u8;
    fn Sleep(ms: u32);
    fn LoadLibraryA(name: *const c_char) -> P;
    fn GetProcAddress(lib: P, name: *const c_char) -> P;
    fn CreateActCtxW(ctx: *const ActCtx) -> P;
    fn ActivateActCtx(ctx: P, cookie: *mut usize) -> i32;
}

#[repr(C)]
struct ActCtx {
    size: u32,
    flags: u32,
    source: W,
    arch: u16,
    lang: u16,
    dir: W,
    resource: W,
    app: W,
    module: P,
}

#[repr(C)]
struct Class {
    style: u32,
    proc: extern "system" fn(P, u32, usize, isize) -> isize,
    extra: [i32; 2],
    instance: P,
    icon: P,
    cursor: P,
    brush: P,
    menu: W,
    name: W,
}

#[repr(C)]
struct Msg {
    hwnd: P,
    msg: u32,
    wp: usize,
    lp: isize,
    rest: [u32; 4],
}

#[repr(C)]
struct FileInfo {
    icon: P,
    index: i32,
    attr: u32,
    name: [u16; 260],
    kind: [u16; 80],
}

#[repr(C)]
struct Column {
    mask: u32,
    fmt: i32,
    width: i32,
    text: W,
    rest: [i32; 8],
}

#[repr(C)]
struct Item {
    mask: u32,
    row: i32,
    col: i32,
    state: [u32; 2],
    text: *mut u16,
    max: i32,
    image: i32,
    rest: [usize; 6],
}

/// WM_NOTIFY's data for LVN_GETDISPINFOW; what comes before `item` is the same for all, and
/// for LVN_ITEMACTIVATE the row is where `item` starts.
#[repr(C)]
struct Notify {
    from: P,
    id: usize,
    code: i32,
    item: Item,
}

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const OPEN_DIALOG: Guid = Guid(0xDC1C5A9C, 0xE88A, 0x4DDE, [0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7]);
const FILE_DIALOG: Guid = Guid(0x42F85136, 0xDB7E, 0x439C, [0x85, 0xF1, 0xE4, 0x07, 0x5D, 0x13, 0x5F, 0xC8]);
const SHELL_ITEM: Guid = Guid(0x43826D1E, 0xE718, 0x42EE, [0xBC, 0x55, 0xA1, 0xE2, 0x61, 0xC3, 0x7B, 0xFE]);

struct Ui {
    g: Api,
    win: P,
    /// those of `BUTTONS`, then Up and Stop
    buttons: Vec<P>,
    place: P,
    list: P,
    bar: P,
    text: P,
    /// icons of a folder and a file
    icons: [i32; 2],
    dpi: i32,
}
// safety: only the main thread uses it (window messages arrive on that one)
unsafe impl Send for Ui {}
unsafe impl Sync for Ui {}
static UI: OnceLock<Ui> = OnceLock::new();
thread_local!(static ROWS: RefCell<Vec<Row>> = RefCell::default());

fn ui() -> &'static Ui {
    UI.get().unwrap()
}

fn w(s: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    s.as_ref().encode_wide().chain([0]).collect()
}

const LIST_COUNT: u32 = 0x102F;
const LIST_NEXT: u32 = 0x100C;
const LIST_STATE: u32 = 0x102B;

extern "system" fn proc(h: P, msg: u32, wp: usize, lp: isize) -> isize {
    let Some(u) = UI.get().filter(|u| u.win == h) else {
        // before the window is complete
        let f = API.get().unwrap();
        return unsafe { (f.0)(h, msg, wp, lp) };
    };
    match msg {
        // WM_SIZE
        5 => layout(),
        // WM_COMMAND (Esc and Enter arrive as 2 and 1)
        0x111 if lp != 0 && wp >> 16 == 0 => {
            let i = (wp & 0xffff).wrapping_sub(100);
            super::click(BUTTONS.iter().map(|b| b.0).chain([Click::Up, Click::Stop]).nth(i).unwrap_or(Click::Up));
        }
        0x111 if wp & 0xffff == 1 => {
            if let [i] = selected()[..] {
                super::enter(i);
            }
        }
        // WM_TIMER
        0x113 => super::tick(),
        // WM_DROPFILES
        0x233 => {
            let d = wp as P;
            let get = |i: u32, b: &mut [u16]| unsafe { (u.g.DragQueryFileW)(d, i, if b.is_empty() { null_mut() } else { b.as_mut_ptr() }, b.len() as u32) };
            let v = (0..get(u32::MAX, &mut []))
                .map(|i| {
                    let mut b = vec![0; get(i, &mut []) as usize + 1];
                    let n = get(i, &mut b);
                    OsString::from_wide(&b[..n as usize]).into()
                })
                .collect();
            unsafe { (u.g.DragFinish)(d) };
            super::dropped(v);
        }
        // WM_NOTIFY
        0x4E => {
            // safety: the system passes a valid structure for these codes of the list
            let n = unsafe { &mut *(lp as *mut Notify) };
            if n.from != u.list {
                return 0;
            }
            match n.code {
                // the text and icon of a row
                -177 => ROWS.with(|r| {
                    let r = r.borrow();
                    let Some(row) = r.get(n.item.row as usize) else { return };
                    if n.item.mask & 1 != 0 && n.item.max > 0 {
                        let t = w(if n.item.col == 0 { &row.name } else { &row.size });
                        let k = (t.len() - 1).min(n.item.max as usize - 1);
                        unsafe {
                            std::ptr::copy_nonoverlapping(t.as_ptr(), n.item.text, k);
                            *n.item.text.add(k) = 0;
                        }
                    }
                    n.item.image = u.icons[!row.dir as usize];
                }),
                -114 => super::enter(n.item.mask as usize),
                // LVN_BEGINDRAG
                -109 => drag_out(),
                _ => {}
            }
        }
        // WM_CLOSE, WM_DESTROY
        0x10 if super::may_close() => unsafe { _ = (u.g.DestroyWindow)(h) },
        0x10 => {}
        2 => unsafe { (u.g.PostQuitMessage)(0) },
        _ => return unsafe { (u.g.DefWindowProcW)(h, msg, wp, lp) },
    }
    0
}

// Dragging out: the receiver is told where the files will be, and they are extracted there
// (a temporary folder) when the button goes up over something that takes them, before the
// receiver gets to move or copy them.

/// FORMATETC, as CF_HDROP in global memory: the only format there is.
#[repr(C)]
struct Format {
    kind: u16,
    device: P,
    aspect: u32,
    index: i32,
    medium: u32,
}

#[repr(C)]
struct Medium {
    kind: u32,
    data: *mut u8,
    owner: P,
}

const HDROP: Format = Format { kind: 15, device: null_mut(), aspect: 1, index: -1, medium: 1 };
const NOT_THERE: i32 = 0x8000_4001u32 as i32;

/// The two objects, each only its table of methods: they live as long as nzip.
#[repr(transparent)]
struct Com([*const c_void; 12]);
// safety: constant function pointers
unsafe impl Sync for Com {}
static DATA: Com = Com([
    data_query as _, one as _, one as _, data_get as _, no as _, data_has as _, no as _, no as _, data_formats as _, no as _, no as _, no as _,
]);
static SOURCE: Com = Com([source_query as _, one as _, one as _, source_go as _, source_look as _, null(), null(), null(), null(), null(), null(), null()]);
static DATA_OBJECT: &Com = &DATA;
static SOURCE_OBJECT: &Com = &SOURCE;
/// Whether the place under the pointer takes the files.
static TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "system" fn one(_: P) -> u32 {
    1
}

/// Methods that are not there (the caller cleans up the arguments on x86-64).
extern "system" fn no(_: P) -> i32 {
    NOT_THERE
}

/// QueryInterface: `id` (all of them end in COM's C000-46) or IUnknown.
unsafe fn query(me: P, want: *const Guid, id: u32, out: *mut P) -> i32 {
    unsafe {
        let ok = ((*want).0 == id || (*want).0 == 0) && (*want).3 == [0xC0, 0, 0, 0, 0, 0, 0, 0x46];
        *out = if ok { me } else { null_mut() };
        if ok { 0 } else { 0x8000_4002u32 as i32 }
    }
}

unsafe extern "system" fn data_query(me: P, want: *const Guid, out: *mut P) -> i32 {
    unsafe { query(me, want, 0x10E, out) }
}

unsafe extern "system" fn source_query(me: P, want: *const Guid, out: *mut P) -> i32 {
    unsafe { query(me, want, 0x121, out) }
}

unsafe extern "system" fn data_has(_: P, f: *const Format) -> i32 {
    let ok = unsafe { (*f).kind == HDROP.kind && (*f).medium & HDROP.medium != 0 };
    if ok { 0 } else { 0x8004_0064u32 as i32 }
}

unsafe extern "system" fn data_get(me: P, f: *const Format, out: *mut Medium) -> i32 {
    let r = unsafe { data_has(me, f) };
    if r == 0 {
        // DROPFILES (where the names start, a point, wide names), names, an empty one
        let mut t: Vec<u16> = vec![20, 0, 0, 0, 0, 0, 0, 0, 1, 0];
        super::drag_paths().iter().for_each(|p| t.extend(w(p)));
        t.push(0);
        // safety: the receiver frees the memory
        unsafe {
            let m = GlobalAlloc(0, t.len() * 2);
            if m.is_null() {
                return 0x8007_000Eu32 as i32;
            }
            std::ptr::copy_nonoverlapping(t.as_ptr().cast(), m, t.len() * 2);
            out.write(Medium { kind: 1, data: m, owner: null_mut() });
        }
    }
    r
}

unsafe extern "system" fn data_formats(_: P, dir: u32, out: *mut P) -> i32 {
    if dir == 1 { unsafe { (ui().g.SHCreateStdEnumFmtEtc)(1, &HDROP, out) } } else { NOT_THERE }
}

/// QueryContinueDrag: go on (0), drop (0x40100) or give up (0x40101).
extern "system" fn source_go(_: P, esc: i32, keys: u32) -> i32 {
    let g = &ui().g;
    if esc != 0 {
        return 0x4_0101;
    }
    if keys & 1 != 0 {
        return 0;
    }
    let wait = || unsafe {
        Sleep(20);
        if (g.GetAsyncKeyState)(27) < 0 {
            super::click(Click::Stop);
        }
        // only this window's: the drag has its own
        let mut m: Msg = std::mem::zeroed();
        while (g.PeekMessageW)(&mut m, ui().win, 0, 0, 1) != 0 {
            (g.DispatchMessageW)(&m);
        }
    };
    if TAKEN.load(std::sync::atomic::Ordering::Relaxed) && super::drag_files(wait) { 0x4_0100 } else { 0x4_0101 }
}

/// GiveFeedback: the usual pointers.
extern "system" fn source_look(_: P, effect: u32) -> i32 {
    TAKEN.store(effect & 3 != 0, std::sync::atomic::Ordering::Relaxed);
    0x4_0102
}

fn drag_out() {
    let u = ui();
    if !super::begin_drag() {
        return;
    }
    TAKEN.store(false, std::sync::atomic::Ordering::Relaxed);
    unsafe {
        // not onto this window
        (u.g.DragAcceptFiles)(u.win, 0);
        // copying or moving: moving the temporary files saves writing them twice
        (u.g.DoDragDrop)(&raw const DATA_OBJECT as P, &raw const SOURCE_OBJECT as P, 3, &mut 0);
        (u.g.DragAcceptFiles)(u.win, 1);
    }
    super::end_drag();
}

/// DefWindowProcW, for messages before `UI` is set.
struct Early(unsafe extern "C" fn(P, u32, usize, isize) -> isize);
static API: OnceLock<Early> = OnceLock::new();

fn layout() {
    let u = ui();
    let px = |n: i32| n * u.dpi / 96;
    let mut r = [0; 4];
    unsafe { (u.g.GetClientRect)(u.win, &mut r) };
    let (wide, high, gap, h) = (r[2], r[3], px(8), px(26));
    let put = |c: P, x: i32, y: i32, w: i32, h: i32| unsafe { (u.g.MoveWindow)(c, x, y, w.max(0), h.max(0), 1) };
    let mut x = gap;
    for &b in &u.buttons[..BUTTONS.len()] {
        put(b, x, gap, px(125), h);
        x += px(125) + px(6);
    }
    let line = gap + h + gap;
    put(u.buttons[BUTTONS.len()], gap, line, px(50), h);
    put(u.place, gap + px(58), line + px(5), wide - px(58) - 2 * gap, px(18));
    let end = high - gap - h;
    put(u.list, gap, line + h + gap, wide - 2 * gap, end - gap - px(14) - gap - line - h);
    unsafe {
        (u.g.SendMessageW)(u.list, 0x101E, 0, (wide - 2 * gap - px(150)).max(px(100)) as isize);
    }
    put(u.bar, gap, end - gap - px(6), wide - 2 * gap, px(8));
    put(u.text, gap, end + px(5), wide - px(90) - 2 * gap, px(18));
    put(u.buttons[BUTTONS.len() + 1], wide - gap - px(80), end, px(80), h);
}

pub fn run(first: impl FnOnce()) -> bool {
    // safety: documented Win32 calls, all on this thread
    unsafe {
        // the version of the controls that has the system's look, by way of a manifest that
        // shell32 carries; before anything loads them
        let sys = w(format!("{}\\System32", std::env::var("SystemRoot").unwrap_or("C:\\Windows".into())));
        let src = w("shell32.dll");
        let kernel = LoadLibraryA(c"kernel32.dll".as_ptr());
        let ctx = CreateActCtxW(&ActCtx { size: size_of::<ActCtx>() as u32, flags: 4 | 8, source: src.as_ptr(), arch: 0, lang: 0, dir: sys.as_ptr(), resource: 124 as W, app: null(), module: null_mut() });
        if ctx as isize != -1 {
            ActivateActCtx(ctx, &mut 0);
        }
        let libs = [kernel].into_iter().chain([c"user32.dll", c"gdi32.dll", c"comctl32.dll", c"ole32.dll", c"shell32.dll"].map(|l| LoadLibraryA(l.as_ptr()))).collect::<Vec<_>>();
        let Some(g) = Api::load(|n| libs.iter().map(|&l| GetProcAddress(l, n.as_ptr())).find(|p| !p.is_null()).unwrap_or(null_mut())) else { return false };
        // a console that was opened just for nzip (it was double-clicked)
        if (g.GetConsoleProcessList)([0; 2].as_mut_ptr(), 2) == 1 {
            (g.FreeConsole)();
        }
        (g.SetProcessDPIAware)();
        (g.OleInitialize)(null_mut());
        (g.InitCommonControlsEx)(&[8, 0x21]);
        let _ = API.set(Early(g.DefWindowProcW));
        let dpi = (g.GetDeviceCaps)((g.GetDC)(null_mut()), 88).max(96);
        // NONCLIENTMETRICSW: its message font is the last but one member
        let mut m = [0u32; 126];
        m[0] = 504;
        (g.SystemParametersInfoW)(0x29, 504, m.as_mut_ptr().cast(), 0);
        let font = (g.CreateFontIndirectW)(m.as_ptr().cast::<u8>().add(408).cast());

        let class = w("nzip");
        (g.RegisterClassW)(&Class { style: 0, proc, extra: [0; 2], instance: null_mut(), icon: null_mut(), cursor: (g.LoadCursorW)(null_mut(), 32512 as W), brush: 16 as P, menu: null(), name: class.as_ptr() });
        let win = (g.CreateWindowExW)(0, class.as_ptr(), class.as_ptr(), 0x02CF_0000, i32::MIN, i32::MIN, 840 * dpi / 96, 580 * dpi / 96, null_mut(), null_mut(), null_mut(), null_mut());
        if win.is_null() {
            return false;
        }
        let make = |ex: u32, class: &str, text: &str, style: u32, id: usize| {
            let c = (g.CreateWindowExW)(ex, w(class).as_ptr(), w(text).as_ptr(), 0x5000_0000 | style, 0, 0, 0, 0, win, id as P, null_mut(), null_mut());
            (g.SendMessageW)(c, 0x30, font as usize, 1);
            c
        };
        let labels = BUTTONS.iter().map(|b| b.1).chain(["Up", "Stop"]);
        let buttons: Vec<P> = labels.enumerate().map(|(i, l)| make(0, "BUTTON", l, 0x1_0000, 100 + i)).collect();
        // one line, cut with dots; names may hold &
        let place = make(0, "STATIC", "", 0xC080, 0);
        // rows are asked for as they show, so long lists cost nothing
        let list = make(0x200, "SysListView32", "", 0x1_1049, 0);
        (g.SendMessageW)(list, 0x1036, 0x1_0020, 0x1_0020);
        for (i, t) in ["Name", "Size"].iter().enumerate() {
            let t = w(t);
            let c = Column { mask: 7, fmt: i as i32, width: 110 * dpi / 96, text: t.as_ptr(), rest: [0; 8] };
            (g.SendMessageW)(list, 0x1061, i, &c as *const Column as isize);
        }
        let mut icons = [0; 2];
        for (i, attr) in [0x10, 0x80].into_iter().enumerate() {
            let mut f: FileInfo = std::mem::zeroed();
            let images = (g.SHGetFileInfoW)(w("x").as_ptr(), attr, &mut f, size_of::<FileInfo>() as u32, 0x4011);
            (g.SendMessageW)(list, 0x1003, 1, images as isize);
            icons[i] = f.index;
        }
        let bar = make(0, "msctls_progress32", "", 0, 0);
        (g.SendMessageW)(bar, 0x406, 0, 1000);
        let text = make(0, "STATIC", "", 0xC080, 0);
        let _ = UI.set(Ui { g, win, buttons, place, list, bar, text, icons, dpi });
        let g = &ui().g;
        progress("", None, false);
        layout();
        first();
        (g.DragAcceptFiles)(win, 1);
        (g.ShowWindow)(win, 5);
        (g.SetTimer)(win, 1, 100, null_mut());
        let mut m: Msg = std::mem::zeroed();
        while (g.GetMessageW)(&mut m, null_mut(), 0, 0) > 0 {
            if (g.IsDialogMessageW)(win, &mut m) == 0 {
                (g.TranslateMessage)(&m);
                (g.DispatchMessageW)(&m);
            }
        }
    }
    true
}

pub fn show(rows: Vec<Row>, place: &str) {
    let u = ui();
    let n = rows.len();
    ROWS.with(|r| *r.borrow_mut() = rows);
    unsafe {
        (u.g.SetWindowTextW)(u.place, w(place).as_ptr());
        // nothing selected, from the top
        let none = Item { mask: 0, row: 0, col: 0, state: [0, 3], text: null_mut(), max: 0, image: 0, rest: [0; 6] };
        (u.g.SendMessageW)(u.list, LIST_STATE, usize::MAX, &none as *const Item as isize);
        (u.g.SendMessageW)(u.list, LIST_COUNT, 0, 0);
        (u.g.SendMessageW)(u.list, LIST_COUNT, n, 0);
    }
}

/// `done`: None: nothing runs; else how far it is in 1/1000, if that is known.
pub fn progress(text: &str, done: Option<Option<u32>>, stop: bool) {
    let u = ui();
    unsafe {
        (u.g.SetWindowTextW)(u.text, w(text).as_ptr());
        (u.g.SendMessageW)(u.bar, 0x402, done.flatten().unwrap_or(0) as usize, 0);
        (u.g.ShowWindow)(u.bar, if done.is_some() { 5 } else { 0 });
        let (last, others) = u.buttons.split_last().unwrap();
        (u.g.ShowWindow)(*last, if stop { 5 } else { 0 });
        for &b in others {
            (u.g.EnableWindow)(b, done.is_none() as i32);
        }
    }
}

pub fn selected() -> Vec<usize> {
    let next = |i: isize| unsafe { (ui().g.SendMessageW)(ui().list, LIST_NEXT, i as usize, 2) as i32 as isize };
    std::iter::successors(Some(next(-1)), |&i| Some(next(i))).take_while(|&i| i >= 0).map(|i| i as usize).collect()
}

pub fn alert(text: &str) {
    unsafe { (ui().g.MessageBoxW)(ui().win, w(text).as_ptr(), w("nzip").as_ptr(), 0x30) };
}

pub fn ask(text: &str) -> bool {
    unsafe { (ui().g.MessageBoxW)(ui().win, w(text).as_ptr(), w("nzip").as_ptr(), 0x24) == 6 }
}

/// Asks for a file or folder, starting in `dir`.
pub fn choose(folder: bool, title: &str, dir: &Path) -> Option<PathBuf> {
    let g = &ui().g;
    // calls method `$n` of the COM object `$o`
    macro_rules! com {
        ($o:expr, $n:expr $(, $a:expr => $t:ty)*) => {
            std::mem::transmute::<*const c_void, unsafe extern "system" fn(P $(, $t)*) -> i32>(*(*($o as *const *const *const c_void)).add($n))($o $(, $a)*)
        };
    }
    // safety: the method numbers are those of IFileDialog and IShellItem in shobjidl.h
    unsafe {
        let mut d = null_mut();
        if (g.CoCreateInstance)(&OPEN_DIALOG, null_mut(), 1, &FILE_DIALOG, &mut d) < 0 {
            return None;
        }
        // real files only, no change of the current folder; a folder
        com!(d, 9, 0x848 | if folder { 0x20 } else { 0 } => u32);
        com!(d, 17, w(title).as_ptr() => W);
        let mut at = null_mut();
        if !dir.as_os_str().is_empty() && (g.SHCreateItemFromParsingName)(w(dir).as_ptr(), null_mut(), &SHELL_ITEM, &mut at) >= 0 {
            com!(d, 12, at => P);
            com!(at, 2);
        }
        let (mut item, mut text, mut path) = (null_mut(), null_mut::<u16>(), None);
        if com!(d, 3, ui().win => P) >= 0 && com!(d, 20, &mut item => *mut P) >= 0 {
            if com!(item, 5, 0x8005_8000 => u32, &mut text => *mut *mut u16) >= 0 {
                let n = (0..).take_while(|&i| *text.add(i) != 0).count();
                path = Some(OsString::from_wide(std::slice::from_raw_parts(text, n)).into());
                (g.CoTaskMemFree)(text.cast());
            }
            com!(item, 2);
        }
        com!(d, 2);
        path
    }
}
