//! An OpenGL context with no window, for the captures (`gaiachess studio --shot`).
//!
//! A surfaceless EGL context on a device the driver lists: the 3D board renders into its
//! own framebuffers anyway, so nothing needs a screen. `GAIA_EGL_DEVICE` picks the device
//! whose DRM node path contains it (`renderD129`, say) — on a machine with two graphics
//! chips, the one a long job is not using.

use std::sync::Arc;

use eframe::glow;

use glutin::api::egl::device::Device;
use glutin::api::egl::display::Display;
use glutin::config::{ConfigSurfaceTypes, ConfigTemplateBuilder};
use glutin::context::{ContextApi, ContextAttributesBuilder, GlProfile, Version};
use glutin::display::GlDisplay;

/// A current context, kept alive with the display it was made on.
pub struct Headless {
    pub gl: Arc<glow::Context>,
    pub device: String,
    _context: glutin::api::egl::context::PossiblyCurrentContext,
    _display: Display,
}

impl Headless {
    pub fn new() -> Result<Headless, String> {
        let wanted = std::env::var("GAIA_EGL_DEVICE").ok();
        let devices: Vec<Device> = Device::query_devices()
            .map_err(|e| format!("no EGL device: {e}"))?
            .collect();
        let path_of = |d: &Device| {
            d.drm_render_device_node_path()
                .or_else(|| d.drm_device_node_path())
                .map(|p| p.display().to_string())
        };
        let device = devices
            .iter()
            .find(|d| match &wanted {
                Some(w) => path_of(d).is_some_and(|p| p.contains(w.as_str())),
                None => path_of(d).is_some(),
            })
            .or_else(|| if wanted.is_none() { devices.first() } else { None })
            .ok_or_else(|| match &wanted {
                Some(w) => format!("no EGL device matches GAIA_EGL_DEVICE={w}"),
                None => "no EGL device".to_string(),
            })?;
        let name = path_of(device).unwrap_or_else(|| "a device without a node".into());

        // SAFETY: no raw display is passed, so there is no handle to keep valid.
        let display = unsafe { Display::with_device(device, None) }
            .map_err(|e| format!("EGL display on {name}: {e}"))?;
        let template = ConfigTemplateBuilder::new()
            .with_surface_type(ConfigSurfaceTypes::empty())
            .build();
        // SAFETY: the template carries no window handle.
        let config = unsafe { display.find_configs(template) }
            .map_err(|e| format!("EGL configs on {name}: {e}"))?
            .next()
            .ok_or_else(|| format!("no EGL config on {name}"))?;
        let attributes = ContextAttributesBuilder::new()
            .with_profile(GlProfile::Core)
            .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
            .build(None);
        // SAFETY: no window handle is shared with the context.
        let context = unsafe { display.create_context(&config, &attributes) }
            .map_err(|e| format!("OpenGL 3.3 context on {name}: {e}"))?;
        let context = context
            .make_current_surfaceless()
            .map_err(|e| format!("surfaceless context on {name}: {e}"))?;
        // SAFETY: the context is current on this thread, and the loader is the display's.
        let gl = unsafe {
            glow::Context::from_loader_function_cstr(|s| display.get_proc_address(s).cast())
        };
        Ok(Headless {
            gl: Arc::new(gl),
            device: name,
            _context: context,
            _display: display,
        })
    }
}
