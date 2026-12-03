//! The studio interface (feature `gui-studio`): an egui window with a path-traced 3D
//! board, the default view, and a flat 2D one, for playing Gaia and nothing else.

pub mod app;
pub mod board;
pub mod board2d;
pub mod board3d;
pub mod editor;
#[cfg(not(target_os = "macos"))]
pub mod headless;
pub mod i18n;
pub mod icons;
pub mod pieces2d;
pub mod shot;

/// macOS has no EGL, hence no context without a window: the captures are not offered
/// there, and the window itself is unaffected.
#[cfg(target_os = "macos")]
pub mod headless {
    pub struct Headless {
        pub gl: std::sync::Arc<eframe::glow::Context>,
        pub device: String,
    }

    impl Headless {
        pub fn new() -> Result<Headless, String> {
            Err("the studio's headless captures need EGL, which macOS does not have".into())
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_window_icon_decodes() {
        let icon = super::window_icon().expect("the embedded icon is a PNG");
        assert_eq!((icon.width, icon.height), (128, 128));
        assert_eq!(icon.rgba.len(), 128 * 128 * 4);
        assert_eq!(icon.rgba[3], 0, "the corner is cut away");
    }
}

use std::sync::Arc;

use eframe::{egui, glow};

/// What the 3D board needs of whatever draws the window: its OpenGL context, and a way
/// to show a texture of its own through egui. The window and the headless captures each
/// provide it.
pub trait GlHost {
    fn gl(&self) -> Option<Arc<glow::Context>>;
    fn register_texture(&mut self, texture: glow::Texture) -> egui::TextureId;
}

impl GlHost for eframe::Frame {
    fn gl(&self) -> Option<Arc<glow::Context>> {
        eframe::Frame::gl(self).cloned()
    }

    fn register_texture(&mut self, texture: glow::Texture) -> egui::TextureId {
        self.register_native_glow_texture(texture)
    }
}

/// The window's icon: a knight drawn by the 3D board's own renderer
/// (`gaiachess studio --shot-icon`), cut into a rounded square.
fn window_icon() -> Option<egui::IconData> {
    let pixmap = resvg::tiny_skia::Pixmap::decode_png(include_bytes!("assets/icon.png")).ok()?;
    let rgba = pixmap
        .pixels()
        .iter()
        .flat_map(|p| {
            let c = p.demultiply();
            [c.red(), c.green(), c.blue(), c.alpha()]
        })
        .collect();
    Some(egui::IconData {
        rgba,
        width: pixmap.width(),
        height: pixmap.height(),
    })
}

/// Opens the studio's window and runs it until it is closed. The engine gets a thread of
/// its own; this one belongs to the window.
pub fn run() -> Result<(), String> {
    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_title(concat!("GaiaChess ", env!("CARGO_PKG_VERSION")))
        // The desktop entry's name: what Wayland compositors match the window to.
        .with_app_id("gaiachess");
    if let Some(icon) = window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport: viewport
            .with_inner_size([1180.0, 820.0])
            .with_min_inner_size([640.0, 480.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "gaiachess-studio",
        options,
        Box::new(|cc| Ok(Box::new(app::StudioApp::new(cc)))),
    )
    .map_err(|e| e.to_string())
}
