//! The window's controls in GTK 3.

use super::{BUTTONS, Click, Row};
use std::ffi::{CStr, CString, OsStr, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::OnceLock;

type P = *mut c_void;
type S = *const c_char;

api! {
    fn gtk_init_check(P, P) -> i32;
    fn g_set_prgname(S);
    fn gtk_window_new(i32) -> P;
    fn gtk_window_set_title(P, S);
    fn gtk_window_set_default_size(P, i32, i32);
    fn gtk_window_set_icon_name(P, S);
    fn gtk_box_new(i32, i32) -> P;
    fn gtk_box_pack_start(P, P, i32, i32, u32);
    fn gtk_container_add(P, P);
    fn gtk_container_set_border_width(P, u32);
    fn gtk_button_new_with_label(S) -> P;
    fn gtk_label_new(S) -> P;
    fn gtk_label_set_text(P, S);
    fn gtk_label_set_xalign(P, f32);
    fn gtk_label_set_ellipsize(P, i32);
    fn gtk_scrolled_window_new(P, P) -> P;
    fn gtk_list_store_newv(i32, *const usize) -> P;
    fn gtk_list_store_insert_with_values(P, P, i32; ...);
    fn gtk_tree_view_new() -> P;
    fn gtk_tree_view_set_model(P, P);
    fn gtk_tree_view_set_fixed_height_mode(P, i32);
    fn gtk_tree_view_append_column(P, P) -> i32;
    fn gtk_tree_view_get_selection(P) -> P;
    fn gtk_tree_view_column_new() -> P;
    fn gtk_tree_view_column_set_title(P, S);
    fn gtk_tree_view_column_set_sizing(P, i32);
    fn gtk_tree_view_column_set_fixed_width(P, i32);
    fn gtk_tree_view_column_set_expand(P, i32);
    fn gtk_tree_view_column_pack_start(P, P, i32);
    fn gtk_tree_view_column_add_attribute(P, P, S, i32);
    fn gtk_cell_renderer_text_new() -> P;
    fn gtk_cell_renderer_pixbuf_new() -> P;
    fn gtk_tree_selection_set_mode(P, i32);
    fn gtk_tree_selection_get_selected_rows(P, P) -> *mut List;
    fn gtk_tree_path_get_indices(P) -> *const i32;
    fn gtk_tree_path_free(P);
    fn g_list_free(*mut List);
    fn gtk_progress_bar_new() -> P;
    fn gtk_progress_bar_set_fraction(P, f64);
    fn gtk_progress_bar_pulse(P);
    fn gtk_widget_show_all(P);
    fn gtk_widget_set_visible(P, i32);
    fn gtk_widget_set_sensitive(P, i32);
    fn gtk_widget_set_no_show_all(P, i32);
    fn gtk_widget_destroy(P);
    fn g_signal_connect_data(P, S, *const c_void, P, P, i32) -> u64;
    fn g_timeout_add(u32, extern "C" fn(P) -> i32, P) -> u32;
    fn gtk_main();
    fn gtk_main_quit();
    fn gtk_message_dialog_new(P, i32, i32, i32, S; ...) -> P;
    fn gtk_dialog_run(P) -> i32;
    fn gtk_file_chooser_native_new(S, P, i32, S, S) -> P;
    fn gtk_native_dialog_run(P) -> i32;
    fn gtk_file_chooser_set_current_folder(P, S) -> i32;
    fn gtk_drag_dest_set(P, i32, *const Target, i32, i32);
    fn gtk_drag_source_set(P, i32, *const Target, i32, i32);
    fn gtk_drag_source_set_icon_name(P, S);
    fn gtk_selection_data_get_target(P) -> P;
    fn gtk_selection_data_set(P, P, i32, *const u8, i32);
    fn gtk_selection_data_set_uris(P, *const *mut c_char) -> i32;
    fn g_filename_to_uri(S, P, P) -> *mut c_char;
    fn gtk_main_iteration() -> i32;
    fn gdk_event_get_button(P, *mut u32) -> i32;
    fn gdk_event_get_state(P, *mut u32) -> i32;
    fn gdk_event_get_coords(P, *mut f64, *mut f64) -> i32;
    fn gtk_tree_view_get_path_at_pos(P, i32, i32, *mut P, P, P, P) -> i32;
    fn gtk_tree_selection_path_is_selected(P, P) -> i32;
    fn gtk_tree_selection_count_selected_rows(P) -> i32;
    fn gtk_tree_selection_unselect_all(P);
    fn gtk_tree_selection_select_path(P, P);
    fn g_bus_get_sync(i32, P, P) -> P;
    fn g_dbus_connection_get_unique_name(P) -> S;
    fn g_dbus_node_info_new_for_xml(S, P) -> P;
    fn g_dbus_node_info_lookup_interface(P, S) -> P;
    fn g_dbus_connection_register_object(P, S, P, *const [usize; 11], P, P, P) -> u32;
    fn g_dbus_method_invocation_return_value(P, P);
    fn g_variant_get_child_value(P, usize) -> P;
    fn g_variant_get_string(P, P) -> S;
    fn g_variant_unref(P);
    fn gtk_selection_data_get_uris(P) -> *mut *mut c_char;
    fn g_filename_from_uri(S, P, P) -> *mut c_char;
    fn g_strfreev(*mut *mut c_char);
    fn gtk_file_chooser_get_filename(P) -> *mut c_char;
    fn g_object_unref(P);
    fn g_free(P);
}

/// GtkTargetEntry: a kind of data to drag or drop.
#[repr(C)]
struct Target {
    name: S,
    flags: u32,
    id: u32,
}

#[repr(C)]
struct List {
    data: P,
    next: *mut List,
}

struct Ui {
    g: Api,
    win: P,
    buttons: Vec<P>,
    place: P,
    view: P,
    bar: P,
    text: P,
    stop: P,
}
// safety: only the main thread uses it (GTK calls back on that one)
unsafe impl Send for Ui {}
unsafe impl Sync for Ui {}
static UI: OnceLock<Ui> = OnceLock::new();

fn ui() -> &'static Ui {
    UI.get().unwrap()
}

fn c(s: impl AsRef<OsStr>) -> CString {
    CString::new(s.as_ref().as_bytes()).unwrap_or_default()
}

extern "C" fn on_click(_: P, which: P) {
    super::click([Click::Up, Click::Stop].into_iter().chain(BUTTONS.map(|b| b.0)).nth(which as usize).unwrap_or(Click::Up));
}

extern "C" fn on_row(_: P, path: P, _: P, _: P) {
    super::enter(unsafe { *(ui().g.gtk_tree_path_get_indices)(path) } as usize);
}

extern "C" fn on_tick(_: P) -> i32 {
    super::tick();
    1
}

extern "C" fn on_close(_: P, _: P, _: P) -> i32 {
    if super::may_close() {
        unsafe { (ui().g.gtk_main_quit)() };
    }
    1
}

extern "C" fn on_drop(_: P, _: P, _: i32, _: i32, data: P, _: u32, _: u32, _: P) {
    let g = &ui().g;
    let mut v = Vec::new();
    // safety: a list of C strings that ends in null, or null
    unsafe {
        let uris = (g.gtk_selection_data_get_uris)(data);
        let mut u = uris;
        while !u.is_null() && !(*u).is_null() {
            v.extend(file_name((g.g_filename_from_uri)(*u, null_mut(), null_mut())));
            u = u.add(1);
        }
        (g.g_strfreev)(uris);
    }
    super::dropped(v);
}

/// The path GLib gave (null: none), which is freed.
unsafe fn file_name(f: *mut c_char) -> Option<PathBuf> {
    unsafe {
        let p = (!f.is_null()).then(|| OsStr::from_bytes(CStr::from_ptr(f).to_bytes()).into());
        (ui().g.g_free)(f.cast());
        p
    }
}

/// Pressing on one of several selected rows keeps them selected, for they may be dragged;
/// `HELD` is that row, which is selected alone if the button goes up without a drag.
static HELD: std::sync::atomic::AtomicPtr<c_void> = std::sync::atomic::AtomicPtr::new(null_mut());

extern "C" fn on_press(view: P, event: P, _: P) -> i32 {
    let g = &ui().g;
    let (mut b, mut keys, mut x, mut y, mut path) = (0, 0, 0.0, 0.0, null_mut());
    release(false);
    unsafe {
        (g.gdk_event_get_button)(event, &mut b);
        (g.gdk_event_get_state)(event, &mut keys);
        (g.gdk_event_get_coords)(event, &mut x, &mut y);
        let sel = (g.gtk_tree_view_get_selection)(view);
        // (not with Shift or Ctrl, which change the selection)
        if b != 1 || keys & 5 != 0 || (g.gtk_tree_selection_count_selected_rows)(sel) < 2 || (g.gtk_tree_view_get_path_at_pos)(view, x as i32, y as i32, &mut path, null_mut(), null_mut(), null_mut()) == 0 {
            return 0;
        }
        let keep = (g.gtk_tree_selection_path_is_selected)(sel, path);
        HELD.store(path, std::sync::atomic::Ordering::Relaxed);
        if keep == 0 {
            release(false);
        }
        keep
    }
}

extern "C" fn on_release(_: P, _: P, _: P) -> i32 {
    release(true);
    0
}

fn release(select: bool) {
    let g = &ui().g;
    let path = HELD.swap(null_mut(), std::sync::atomic::Ordering::Relaxed);
    if path.is_null() {
        return;
    }
    unsafe {
        if select {
            let sel = (g.gtk_tree_view_get_selection)(ui().view);
            (g.gtk_tree_selection_unselect_all)(sel);
            (g.gtk_tree_selection_select_path)(sel, path);
        }
        (g.gtk_tree_path_free)(path);
    }
}

/// The ways out: KDE's file manager and desktop are told by D-Bus to say where to extract to
/// (the way of KDE's own archiver); other programs get files in a temporary folder.
const SERVICE: u32 = 1;
const OBJECT: u32 = 2;
const FILES: u32 = 3;
const PATH: &CStr = c"/nzip";
/// Programs ask for the files as soon as the pointer is over them, so not more than this.
const MOST: u64 = 1 << 30;

extern "C" fn on_drag(_: P, _: P, _: P) {
    release(false);
    super::begin_drag();
}

extern "C" fn on_drag_data(_: P, _: P, data: P, id: u32, _: u32, _: P) {
    let g = &ui().g;
    let set = |b: &[u8]| unsafe { (g.gtk_selection_data_set)(data, (g.gtk_selection_data_get_target)(data), 8, b.as_ptr(), b.len() as i32) };
    match id {
        SERVICE => set(service().map_or(&[], |s| s.to_bytes())),
        OBJECT => set(PATH.to_bytes()),
        _ if super::with(|s| s.drag.bytes) > MOST => progress("Too much to drag to that program: use Extract selected.", None, false),
        _ if super::drag_files(|| unsafe { _ = (g.gtk_main_iteration)() }) => unsafe {
            let mut v: Vec<*mut c_char> = super::drag_paths().iter().map(|p| (g.g_filename_to_uri)(c(p).as_ptr(), null_mut(), null_mut())).collect();
            v.push(null_mut());
            (g.gtk_selection_data_set_uris)(data, v.as_ptr());
            v.iter().for_each(|&u| (g.g_free)(u.cast()));
        },
        _ => {}
    }
}

/// nzip's name on D-Bus, where it is found once something is dragged.
fn service() -> Option<&'static CStr> {
    static NAME: OnceLock<Option<CString>> = OnceLock::new();
    const XML: &CStr = c"<node><interface name='org.kde.ark.DndExtract'><method name='extractSelectedFilesTo'><arg type='s' direction='in'/></method></interface></node>";
    extern "C" fn call(_: P, _: S, _: S, _: S, _: S, args: P, back: P, _: P) {
        let g = &ui().g;
        // safety: D-Bus calls come with the declared arguments, here one string
        unsafe {
            let v = (g.g_variant_get_child_value)(args, 0);
            let dir = Path::new(OsStr::from_bytes(CStr::from_ptr((g.g_variant_get_string)(v, null_mut())).to_bytes())).to_path_buf();
            (g.g_variant_unref)(v);
            (g.g_dbus_method_invocation_return_value)(back, null_mut());
            if dir.is_dir() {
                super::dropped_in(dir);
            } else {
                progress("Only folders on this computer can be extracted to.", None, false);
            }
        }
    }
    // GDBusInterfaceVTable: the function for calls; the rest is unused
    static mut TABLE: [usize; 11] = [0; 11];
    NAME.get_or_init(|| unsafe {
        let g = &ui().g;
        let bus = (g.g_bus_get_sync)(2, null_mut(), null_mut());
        if bus.is_null() {
            return None;
        }
        let info = (g.g_dbus_node_info_lookup_interface)((g.g_dbus_node_info_new_for_xml)(XML.as_ptr(), null_mut()), c"org.kde.ark.DndExtract".as_ptr());
        TABLE[0] = call as *const () as usize;
        (g.g_dbus_connection_register_object)(bus, PATH.as_ptr(), info, &raw const TABLE, null_mut(), null_mut(), null_mut());
        let name = (g.g_dbus_connection_get_unique_name)(bus);
        (!name.is_null()).then(|| CStr::from_ptr(name).to_owned())
    })
    .as_deref()
}

pub fn run(first: impl FnOnce()) -> bool {
    unsafe extern "C" {
        fn dlopen(name: S, flags: i32) -> P;
        fn dlsym(lib: P, name: S) -> P;
    }
    // safety: GTK's documented calls, all on this thread
    unsafe {
        let lib = dlopen(c"libgtk-3.so.0".as_ptr(), 1);
        if lib.is_null() {
            return false;
        }
        let Some(g) = Api::load(|n| dlsym(lib, n.as_ptr())) else { return false };
        (g.g_set_prgname)(c"nzip".as_ptr());
        if (g.gtk_init_check)(null_mut(), null_mut()) == 0 {
            return false;
        }
        let win = (g.gtk_window_new)(0);
        (g.gtk_window_set_title)(win, c"nzip".as_ptr());
        (g.gtk_window_set_icon_name)(win, c"package-x-generic".as_ptr());
        (g.gtk_window_set_default_size)(win, 820, 560);
        let all = (g.gtk_box_new)(1, 6);
        (g.gtk_container_set_border_width)(all, 8);
        (g.gtk_container_add)(win, all);
        let on = |w: P, sig: &CStr, f: *const c_void, n: usize| (g.g_signal_connect_data)(w, sig.as_ptr(), f, n as P, null_mut(), 0);
        let button = |to: P, label: &str, n: usize| {
            let b = (g.gtk_button_new_with_label)(c(label).as_ptr());
            on(b, c"clicked", on_click as *const c_void, n);
            (g.gtk_box_pack_start)(to, b, 0, 0, 0);
            b
        };
        let label = |to: P| {
            let l = (g.gtk_label_new)(c"".as_ptr());
            (g.gtk_label_set_xalign)(l, 0.0);
            (g.gtk_label_set_ellipsize)(l, 2);
            (g.gtk_box_pack_start)(to, l, 1, 1, 0);
            l
        };
        let row = || {
            let b = (g.gtk_box_new)(0, 6);
            (g.gtk_box_pack_start)(all, b, 0, 0, 0);
            b
        };
        let top = row();
        let mut buttons: Vec<P> = BUTTONS.iter().enumerate().map(|(i, b)| button(top, b.1, i + 2)).collect();
        let path = row();
        buttons.push(button(path, "Up", 0));
        let place = label(path);

        let view = (g.gtk_tree_view_new)();
        for (i, title, attr) in [(0, c"Name", c"text"), (1, c"Size", c"text")] {
            let col = (g.gtk_tree_view_column_new)();
            (g.gtk_tree_view_column_set_title)(col, title.as_ptr());
            (g.gtk_tree_view_column_set_sizing)(col, 2);
            if i == 0 {
                let icon = (g.gtk_cell_renderer_pixbuf_new)();
                (g.gtk_tree_view_column_pack_start)(col, icon, 0);
                (g.gtk_tree_view_column_add_attribute)(col, icon, c"icon-name".as_ptr(), 2);
                (g.gtk_tree_view_column_set_expand)(col, 1);
            } else {
                (g.gtk_tree_view_column_set_fixed_width)(col, 120);
            }
            let cell = (g.gtk_cell_renderer_text_new)();
            (g.gtk_tree_view_column_pack_start)(col, cell, 1);
            (g.gtk_tree_view_column_add_attribute)(col, cell, attr.as_ptr(), i);
            (g.gtk_tree_view_append_column)(view, col);
        }
        // rows of one height: long lists show at once
        (g.gtk_tree_view_set_fixed_height_mode)(view, 1);
        (g.gtk_tree_selection_set_mode)((g.gtk_tree_view_get_selection)(view), 3);
        on(view, c"row-activated", on_row as *const c_void, 0);
        let scroll = (g.gtk_scrolled_window_new)(null_mut(), null_mut());
        (g.gtk_container_add)(scroll, view);
        (g.gtk_box_pack_start)(all, scroll, 1, 1, 0);

        let bar = (g.gtk_progress_bar_new)();
        (g.gtk_box_pack_start)(all, bar, 0, 0, 0);
        let end = row();
        let text = label(end);
        let stop = button(end, "Stop", 1);
        (g.gtk_widget_set_no_show_all)(bar, 1);
        (g.gtk_widget_set_no_show_all)(stop, 1);
        // files, to copy; GTK does the rest
        // (4: from other programs)
        let uris = c"text/uri-list".as_ptr();
        (g.gtk_drag_dest_set)(win, 7, &Target { name: uris, flags: 4, id: 0 }, 1, 2);
        let ways = [(c"application/x-kde-ark-dndextract-service".as_ptr(), SERVICE), (c"application/x-kde-ark-dndextract-path".as_ptr(), OBJECT), (uris, FILES)];
        (g.gtk_drag_source_set)(view, 0x100, ways.map(|(name, id)| Target { name, flags: 0, id }).as_ptr(), 3, 2);
        (g.gtk_drag_source_set_icon_name)(view, c"package-x-generic".as_ptr());
        on(view, c"drag-begin", on_drag as *const c_void, 0);
        on(view, c"drag-data-get", on_drag_data as *const c_void, 0);
        // after GTK's own, which starts the drag
        on(view, c"button-press-event", on_press as *const c_void, 0);
        on(view, c"button-release-event", on_release as *const c_void, 0);
        on(win, c"drag-data-received", on_drop as *const c_void, 0);
        on(win, c"delete-event", on_close as *const c_void, 0);
        (g.gtk_widget_show_all)(win);
        let _ = UI.set(Ui { g, win, buttons, place, view, bar, text, stop });
        first();
        (ui().g.g_timeout_add)(100, on_tick, null_mut());
        (ui().g.gtk_main)();
    }
    true
}

pub fn show(rows: Vec<Row>, place: &str) {
    let (u, g) = (ui(), &ui().g);
    const TEXT: usize = 16 << 2; // G_TYPE_STRING
    unsafe {
        (g.gtk_label_set_text)(u.place, c(place).as_ptr());
        let m = (g.gtk_list_store_newv)(3, [TEXT; 3].as_ptr());
        for r in rows {
            let icon = if r.dir { c"folder" } else { c"text-x-generic" };
            (g.gtk_list_store_insert_with_values)(m, null_mut(), -1, 0i32, c(r.name).as_ptr(), 1i32, c(r.size).as_ptr(), 2i32, icon.as_ptr(), -1i32);
        }
        (g.gtk_tree_view_set_model)(u.view, m);
        (g.g_object_unref)(m);
    }
}

/// `done`: None: nothing runs; else how far it is in 1/1000, if that is known.
pub fn progress(text: &str, done: Option<Option<u32>>, stop: bool) {
    let (u, g) = (ui(), &ui().g);
    unsafe {
        (g.gtk_label_set_text)(u.text, c(text).as_ptr());
        match done.flatten() {
            Some(d) => (g.gtk_progress_bar_set_fraction)(u.bar, d as f64 / 1000.0),
            None => (g.gtk_progress_bar_pulse)(u.bar),
        }
        (g.gtk_widget_set_visible)(u.bar, done.is_some() as i32);
        (g.gtk_widget_set_visible)(u.stop, stop as i32);
        for &b in &u.buttons {
            (g.gtk_widget_set_sensitive)(b, done.is_none() as i32);
        }
    }
}

pub fn selected() -> Vec<usize> {
    let g = &ui().g;
    let mut v = Vec::new();
    unsafe {
        let list = (g.gtk_tree_selection_get_selected_rows)((g.gtk_tree_view_get_selection)(ui().view), null_mut());
        let mut l = list;
        while let Some(e) = l.as_ref() {
            v.push(*(g.gtk_tree_path_get_indices)(e.data) as usize);
            (g.gtk_tree_path_free)(e.data);
            l = e.next;
        }
        (g.g_list_free)(list);
    }
    v
}

fn message(text: &str, kind: i32, buttons: i32) -> i32 {
    let g = &ui().g;
    unsafe {
        let d = (g.gtk_message_dialog_new)(ui().win, 1, kind, buttons, c"%s".as_ptr(), c(text).as_ptr());
        let r = (g.gtk_dialog_run)(d);
        (g.gtk_widget_destroy)(d);
        r
    }
}

pub fn alert(text: &str) {
    message(text, 1, 2);
}

pub fn ask(text: &str) -> bool {
    message(text, 2, 4) == -8
}

/// Asks for a file or folder, starting in `dir`.
pub fn choose(folder: bool, title: &str, dir: &Path) -> Option<PathBuf> {
    let g = &ui().g;
    unsafe {
        let d = (g.gtk_file_chooser_native_new)(c(title).as_ptr(), ui().win, 2 * folder as i32, null_mut(), null_mut());
        if !dir.as_os_str().is_empty() {
            (g.gtk_file_chooser_set_current_folder)(d, c(dir).as_ptr());
        }
        let f = if (g.gtk_native_dialog_run)(d) == -3 { (g.gtk_file_chooser_get_filename)(d) } else { null_mut() };
        (g.g_object_unref)(d);
        file_name(f)
    }
}
