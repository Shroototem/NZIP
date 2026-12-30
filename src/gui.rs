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

#[cfg(not(windows))]
mod ui {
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
}

#[cfg(windows)]
mod ui {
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
}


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
