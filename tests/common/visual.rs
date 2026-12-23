//! Host driver for the visual pipeline: HTML in, PNG out, with every stage in
//! its own sandboxed guest module.
//!
//! The document modules share one store. Images are decoded one at a time in a
//! disposable store each, so a hostile file never shares memory with the page.

use Val::{I32, I64};
use shoken::{Imports, InstanceConfig, InstanceId, Store, Val};

use super::{
    css_module, dom_module, font_module, html_module, image_module, layout_module, raster_module,
    repo_root,
};

/// Bundled fonts and the families they stand in for.
const FONTS: [(&str, &[&str]); 3] = [
    ("Sans", &["liberation sans", "sans-serif", "arial"]),
    (
        "Serif",
        &["liberation serif", "serif", "times", "times new roman"],
    ),
    (
        "Mono",
        &["liberation mono", "monospace", "courier", "courier new"],
    ),
];
/// Largest image accepted, in pixels.
const MAX_IMAGE_PIXELS: i64 = 1 << 24;
/// `raster_render` scale of one device pixel per CSS pixel.
pub const SCALE_ONE: i32 = 1024;
const WHITE: i32 = -1;

const KIND: i32 = 0;
const FIRST_CHILD: i32 = 3;
const NEXT_SIBLING: i32 = 6;
const ELEMENT: i64 = 1;

/// Decoded image: width, height, and RGBA8 pixels.
type Image = (i32, i32, Vec<u8>);

/// Loads the bytes behind a URL in the page, or `None` when unavailable.
pub type Loader<'a> = &'a dyn Fn(&str) -> Option<Vec<u8>>;

/// Limits that fit a full page: rasterizing needs memory for its frame, and
/// layout recurses once per nested box.
pub fn config() -> InstanceConfig {
    InstanceConfig {
        max_memory_pages: 8192,
        stack_bytes: 1 << 20,
        ..InstanceConfig::default()
    }
}

/// Linked guest modules showing one document.
pub struct Page {
    pub store: Store,
    pub dom: InstanceId,
    pub html: InstanceId,
    pub css: InstanceId,
    pub font: InstanceId,
    pub layout: InstanceId,
    pub raster: InstanceId,
    pub doc: i64,
    pub sheet: i64,
    size: (i32, i32),
}

/// Calls an export and returns its scalar, which may be a negative error code.
pub fn call(store: &mut Store, inst: InstanceId, func: &str, args: &[Val]) -> i64 {
    match store.call(inst, func, args).expect(func).as_slice() {
        [I64(v)] => *v,
        other => panic!("{func}: unexpected return {other:?}"),
    }
}

/// Stages `bytes` as the input of module `prefix`.
pub fn stage(store: &mut Store, inst: InstanceId, prefix: &str, bytes: &[u8]) {
    let len = i32::try_from(bytes.len()).expect("staged length");
    let reset = format!("{prefix}_stage_reset");
    assert_eq!(call(store, inst, &reset, &[I32(len)]), 0, "{reset}");
    let push = format!("{prefix}_push_u64");
    for chunk in bytes.chunks(8) {
        let mut word = [0; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        let args = [I64(i64::from_le_bytes(word)), I32(chunk.len() as i32)];
        assert_eq!(call(store, inst, &push, &args), 0, "{push}");
    }
}

/// Reads `len` bytes of output from module `prefix`.
pub fn pull(store: &mut Store, inst: InstanceId, prefix: &str, len: i64) -> Vec<u8> {
    let len = usize::try_from(len).unwrap_or_else(|_| panic!("{prefix} returned {len}"));
    let name = format!("{prefix}_pull_u64");
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        let word = call(store, inst, &name, &[I32(out.len() as i32)]);
        out.extend_from_slice(&word.to_le_bytes());
    }
    out.truncate(len);
    out
}

/// Decodes the first frame of `bytes` in a store of its own.
pub fn decode_image(bytes: &[u8]) -> Option<Image> {
    let mut store = Store::new(config());
    let image = store.instantiate(image_module(), &Imports::new()).ok()?;
    stage(&mut store, image, "image", bytes);
    let head = call(&mut store, image, "image_open", &[I64(MAX_IMAGE_PIXELS)]);
    if head < 0 || call(&mut store, image, "image_next", &[]) <= 0 {
        return None;
    }
    let (w, h) = (head >> 24 & 0xFF_FFFF, head & 0xFF_FFFF);
    let pixels = pull(&mut store, image, "image", w * h * 4);
    Some((w as i32, h as i32, pixels))
}

impl Page {
    /// Parses and lays out `html` in a `width` by `height` viewport.
    pub fn load(html: &str, width: i32, height: i32, loader: Loader) -> Self {
        let mut store = Store::new(config());
        let dom = store
            .instantiate(dom_module(), &Imports::new())
            .expect("instantiate dom");
        let font = store
            .instantiate(font_module(), &Imports::new())
            .expect("instantiate font");
        let mut link = |module, peers: &[(&str, InstanceId)]| {
            let mut imports = Imports::new();
            for &(name, peer) in peers {
                imports.add_instance(name, &store, peer);
            }
            store.instantiate(module, &imports).expect("instantiate")
        };
        let html_inst = link(html_module(), &[("dom", dom)]);
        let css = link(css_module(), &[("dom", dom)]);
        let peers = [("dom", dom), ("css", css), ("font", font)];
        let layout = link(layout_module(), &peers);
        let raster = link(raster_module(), &[("font", font)]);
        let mut page = Self {
            store,
            dom,
            html: html_inst,
            css,
            font,
            layout,
            raster,
            doc: 0,
            sheet: 0,
            size: (width, height),
        };
        page.open_fonts();
        page.parse(html, loader);
        page.load_images(loader);
        page
    }

    fn open_fonts(&mut self) {
        for (file, families) in FONTS {
            let path = format!("wasm/font/fonts/Liberation{file}-Regular.ttf");
            let bytes = std::fs::read(repo_root().join(path)).expect("bundled font");
            stage(&mut self.store, self.font, "font", &bytes);
            let handle = call(&mut self.store, self.font, "font_open", &[I32(0)]);
            assert!(handle > 0, "font_open returned {handle}");
            for family in families {
                stage(&mut self.store, self.layout, "layout", family.as_bytes());
                self.layout("layout_font", &[I64(handle), I32(400), I32(0)]);
            }
        }
    }

    fn parse(&mut self, html: &str, loader: Loader) {
        let (store, inst) = (&mut self.store, self.html);
        stage(store, inst, "html", b"");
        self.doc = call(store, inst, "html_begin", &[I32(0)]);
        assert!(self.doc > 0, "html_begin returned {}", self.doc);
        stage(store, inst, "html", html.as_bytes());
        let status = call(store, inst, "html_feed", &[I64(self.doc), I32(1)]);
        assert!(status >= 0, "html_feed returned {status}");

        let mut source = String::new();
        for (node, name) in self.elements() {
            let text = match name.as_str() {
                "style" => {
                    let len = self.dom("dom_read", &[I64(node), I32(-1)]);
                    let text = pull(&mut self.store, self.dom, "dom", len);
                    Some(String::from_utf8_lossy(&text).into_owned())
                }
                "link" => self
                    .attr(node, "rel")
                    .filter(|rel| rel.eq_ignore_ascii_case("stylesheet"))
                    .and_then(|_| self.attr(node, "href"))
                    .and_then(|href| loader(&href))
                    .map(|bytes| String::from_utf8_lossy(&bytes).into_owned()),
                _ => None,
            };
            match (text, self.attr(node, "media")) {
                (Some(t), Some(media)) => source += &format!("@media {media} {{\n{t}\n}}\n"),
                (Some(t), None) => source += &(t + "\n"),
                (None, _) => {}
            }
        }
        stage(&mut self.store, self.css, "css", source.as_bytes());
        self.sheet = call(&mut self.store, self.css, "css_parse", &[]);
        assert!(self.sheet > 0, "css_parse returned {}", self.sheet);
        let ua = call(&mut self.store, self.css, "css_ua_sheet", &[]);
        let adopt = [I64(self.sheet), I64(ua), I32(0)];
        assert_eq!(call(&mut self.store, self.css, "css_adopt", &adopt), 0);
        let (w, h) = self.size;
        self.set_viewport(w, h);
    }

    /// Resizes the viewport and lays out again.
    pub fn set_viewport(&mut self, width: i32, height: i32) {
        self.size = (width, height);
        let args = [I64(self.sheet), I32(width), I32(height)];
        assert_eq!(call(&mut self.store, self.css, "css_viewport", &args), 0);
        self.layout("layout_viewport", &args[1..]);
        self.update();
    }

    /// Lays out if anything changed, and returns whether it did.
    pub fn update(&mut self) -> bool {
        self.layout("layout_update", &[I64(self.sheet), I64(self.doc)]) == 1
    }

    fn load_images(&mut self, loader: Loader) {
        for (node, name) in self.elements() {
            if name != "img" {
                continue;
            }
            let bytes = self.attr(node, "src").and_then(|src| loader(&src));
            if let Some((image, w, h)) = bytes.and_then(|b| self.add_image(&b)) {
                self.layout("layout_natural", &[I64(node), I64(image), I32(w), I32(h)]);
            }
        }
        self.update();
        let len = self.layout("layout_missing_images", &[]);
        let urls = pull(&mut self.store, self.layout, "layout", len);
        for url in String::from_utf8_lossy(&urls).lines() {
            if let Some((image, w, h)) = loader(url).and_then(|b| self.add_image(&b)) {
                stage(&mut self.store, self.layout, "layout", url.as_bytes());
                self.layout("layout_image", &[I64(image), I32(w), I32(h)]);
            }
        }
    }

    /// Decodes an image and hands its pixels to the rasterizer.
    fn add_image(&mut self, bytes: &[u8]) -> Option<(i64, i32, i32)> {
        let (w, h, pixels) = decode_image(bytes)?;
        stage(&mut self.store, self.raster, "raster", &pixels);
        let args = [I32(w), I32(h)];
        let image = call(&mut self.store, self.raster, "raster_image", &args);
        (image > 0).then_some((image, w, h))
    }

    /// Calls a `layout` export that must succeed.
    pub fn layout(&mut self, func: &str, args: &[Val]) -> i64 {
        let v = call(&mut self.store, self.layout, func, args);
        assert!(v >= 0, "{func} returned {v}");
        v
    }

    fn dom(&mut self, func: &str, args: &[Val]) -> i64 {
        call(&mut self.store, self.dom, func, args)
    }

    /// Every element with its name, in document order.
    pub fn elements(&mut self) -> Vec<(i64, String)> {
        let mut out = Vec::new();
        let mut stack = vec![self.doc];
        while let Some(node) = stack.pop() {
            if self.dom("dom_get", &[I64(node), I32(KIND)]) == ELEMENT {
                let len = self.dom("dom_read", &[I64(node), I32(0)]);
                let name = pull(&mut self.store, self.dom, "dom", len);
                out.push((node, String::from_utf8_lossy(&name).into_owned()));
            }
            for (from, key) in [(node, NEXT_SIBLING), (node, FIRST_CHILD)] {
                let next = self.dom("dom_get", &[I64(from), I32(key)]);
                if next > 0 {
                    stack.push(next);
                }
            }
        }
        out
    }

    /// Attribute `name` of an element.
    pub fn attr(&mut self, node: i64, name: &str) -> Option<String> {
        self.stage_dom(0, name);
        let len = self.dom("dom_read", &[I64(node), I32(2)]);
        (len >= 0).then(|| {
            let v = pull(&mut self.store, self.dom, "dom", len);
            String::from_utf8_lossy(&v).into_owned()
        })
    }

    /// Stages a string in one of the two `dom` slots.
    pub fn stage_dom(&mut self, slot: i32, s: &str) {
        let args = [I32(slot), I32(s.len() as i32)];
        assert_eq!(self.dom("dom_stage_reset", &args), 0);
        for chunk in s.as_bytes().chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            let word = I64(i64::from_le_bytes(word));
            let args = [I32(slot), word, I32(chunk.len() as i32)];
            assert_eq!(self.dom("dom_push_u64", &args), 0);
        }
    }

    /// Element whose `id` attribute is `id`.
    pub fn by_id(&mut self, id: &str) -> i64 {
        let all = self.elements();
        all.into_iter()
            .map(|(n, _)| n)
            .find(|&n| self.attr(n, "id").as_deref() == Some(id))
            .unwrap_or_else(|| panic!("no element #{id}"))
    }

    /// Words written by a `layout` query returning a count of `per`-word items.
    pub fn words(&mut self, func: &str, args: &[Val], per: i64) -> Vec<i64> {
        let n = self.layout(func, args);
        let bytes = pull(&mut self.store, self.layout, "layout", n * per * 8);
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|w| i64::from_le_bytes(*w))
            .collect()
    }

    /// Page size in CSS pixels, at least the viewport.
    pub fn page_size(&mut self) -> (i32, i32) {
        let v = self.layout("layout_page_size", &[]);
        let (w, h) = self.size;
        (((v >> 32) as i32).max(w), (v as i32).max(h))
    }

    /// Stages the current display list for rasterizing.
    pub fn paint(&mut self) {
        let len = self.layout("layout_paint", &[]);
        let list = pull(&mut self.store, self.layout, "layout", len);
        stage(&mut self.store, self.raster, "raster", &list);
    }

    /// RGBA8 pixels of a device-pixel tile of the painted page on white.
    pub fn tile(&mut self, x: i32, y: i32, w: i32, h: i32, scale: i32) -> Vec<u8> {
        let len = self.render(x, y, w, h, scale);
        pull(&mut self.store, self.raster, "raster", len)
    }

    fn render(&mut self, x: i32, y: i32, w: i32, h: i32, scale: i32) -> i64 {
        let args = [x, y, w, h, scale, WHITE].map(I32);
        let len = call(&mut self.store, self.raster, "raster_render", &args);
        assert!(len >= 0, "raster_render returned {len}");
        len
    }

    /// PNG of the whole page at `scale` 1/1024ths of a device pixel per pixel.
    pub fn png(&mut self, scale: i32) -> Vec<u8> {
        self.paint();
        let (w, h) = self.page_size();
        let device = |v: i32| (i64::from(v) * i64::from(scale) / i64::from(SCALE_ONE)) as i32;
        self.render(0, 0, device(w), device(h), scale);
        let len = call(&mut self.store, self.raster, "raster_png", &[]);
        pull(&mut self.store, self.raster, "raster", len)
    }
}
