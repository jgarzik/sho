//! CSS Color 4 parsing into 8-bit sRGB and canonical serialization.

/// Straight-alpha sRGB color packed as `0xAABBGGRR` (bytes R, G, B, A).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Color(pub u32);

impl Color {
    pub const TRANSPARENT: Self = Self(0);
    pub const BLACK: Self = Self::rgba(0, 0, 0, 255);
    pub const WHITE: Self = Self::rgba(255, 255, 255, 255);

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self(u32::from_le_bytes([r, g, b, a]))
    }

    pub const fn channels(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }

    pub const fn alpha(self) -> u8 {
        self.channels()[3]
    }

    fn from_unit(rgb: [f64; 3], alpha: f64) -> Self {
        let byte = |v: f64| (v * 255.0).round().clamp(0.0, 255.0) as u8;
        Self::rgba(byte(rgb[0]), byte(rgb[1]), byte(rgb[2]), byte(alpha))
    }

    /// Parses any absolute CSS `<color>`. `currentcolor` and unknown syntax
    /// return `None`; the caller owns inheritance.
    pub fn parse(input: &str) -> Option<Self> {
        let s = input.trim().to_ascii_lowercase();
        if let Some(hex) = s.strip_prefix('#') {
            return parse_hex(hex);
        }
        if let Some((name, rest)) = s.split_once('(') {
            return parse_function(name, rest.strip_suffix(')')?);
        }
        if s == "transparent" {
            return Some(Self::TRANSPARENT);
        }
        let i = NAMED.binary_search_by(|e| e.0.cmp(&s)).ok()?;
        let [_, r, g, b] = NAMED[i].1.to_be_bytes();
        Some(Self::rgba(r, g, b, 255))
    }

    /// Serializes as `rgb(r, g, b)` or `rgba(r, g, b, a)`, matching CSSOM: alpha
    /// uses two decimals when they round-trip and three otherwise.
    pub fn to_css(self) -> String {
        let [r, g, b, a] = self.channels();
        if a == 255 {
            return format!("rgb({r}, {g}, {b})");
        }
        let alpha = f64::from(a) / 255.0;
        let two = (alpha * 100.0).round() / 100.0;
        let short = if (two * 255.0).round() as u8 == a {
            two
        } else {
            (alpha * 1000.0).round() / 1000.0
        };
        format!("rgba({r}, {g}, {b}, {short})")
    }
}

fn parse_hex(hex: &str) -> Option<Color> {
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let v = u32::from_str_radix(hex, 16).ok()?;
    let wide = |n: u32| (n & 15) as u8 * 17;
    Some(match hex.len() {
        3 => Color::rgba(wide(v >> 8), wide(v >> 4), wide(v), 255),
        4 => Color::rgba(wide(v >> 12), wide(v >> 8), wide(v >> 4), wide(v)),
        6 => Color::rgba((v >> 16) as u8, (v >> 8) as u8, v as u8, 255),
        8 => Color((v).swap_bytes()),
        _ => return None,
    })
}

/// Numeric component: plain number, or percentage scaled so 100% is `full`.
fn component(t: &str, full: f64) -> Option<f64> {
    let v = match t.strip_suffix('%') {
        Some(p) => p.parse::<f64>().ok()? * full / 100.0,
        None if t == "none" => 0.0,
        None => t.parse().ok()?,
    };
    v.is_finite().then_some(v)
}

/// Hue in degrees.
fn hue(t: &str) -> Option<f64> {
    let (num, k) = if let Some(n) = t.strip_suffix("deg") {
        (n, 1.0)
    } else if let Some(n) = t.strip_suffix("grad") {
        (n, 0.9)
    } else if let Some(n) = t.strip_suffix("rad") {
        (n, 180.0 / std::f64::consts::PI)
    } else if let Some(n) = t.strip_suffix("turn") {
        (n, 360.0)
    } else {
        (t, 1.0)
    };
    Some((component(num, 0.0)? * k).rem_euclid(360.0))
}

fn parse_function(name: &str, args: &str) -> Option<Color> {
    let (args, slash) = match args.split_once('/') {
        Some((a, b)) => (a, Some(b.trim())),
        None => (args, None),
    };
    let comma = args.contains(',');
    let mut parts: Vec<&str> = if comma {
        args.split(',').map(str::trim).collect()
    } else {
        args.split_ascii_whitespace().collect()
    };
    let space = if name == "color" && !parts.is_empty() {
        parts.remove(0)
    } else {
        ""
    };
    let alpha = match (parts.len(), slash) {
        (3, a) => a,
        (4, None) if comma => parts.pop(),
        _ => return None,
    };
    let alpha = alpha
        .map_or(Some(1.0), |a| component(a, 1.0))?
        .clamp(0.0, 1.0);
    let [x, y, z] = [parts[0], parts[1], parts[2]];
    let rgb = match name {
        "rgb" | "rgba" => [
            component(x, 255.0)? / 255.0,
            component(y, 255.0)? / 255.0,
            component(z, 255.0)? / 255.0,
        ],
        "hsl" | "hsla" => {
            let s = component(y, 100.0)?.clamp(0.0, 100.0) / 100.0;
            let l = component(z, 100.0)?.clamp(0.0, 100.0) / 100.0;
            hsl(hue(x)?, s, l)
        }
        "hwb" => {
            let (w, b) = (component(y, 100.0)? / 100.0, component(z, 100.0)? / 100.0);
            if w + b >= 1.0 {
                [w / (w + b); 3]
            } else {
                hsl(hue(x)?, 1.0, 0.5).map(|c| c * (1.0 - w - b) + w)
            }
        }
        "lab" => lab(
            component(x, 100.0)?,
            component(y, 125.0)?,
            component(z, 125.0)?,
        ),
        "lch" => {
            let (c, h) = (component(y, 150.0)?, hue(z)?.to_radians());
            lab(component(x, 100.0)?, c * h.cos(), c * h.sin())
        }
        "oklab" => oklab(component(x, 1.0)?, component(y, 0.4)?, component(z, 0.4)?),
        "oklch" => {
            let (c, h) = (component(y, 0.4)?, hue(z)?.to_radians());
            oklab(component(x, 1.0)?, c * h.cos(), c * h.sin())
        }
        "color" => {
            let v = [component(x, 1.0)?, component(y, 1.0)?, component(z, 1.0)?];
            match space {
                "srgb" => v,
                "srgb-linear" => v.map(gamma),
                "display-p3" => p3(v),
                _ => return None,
            }
        }
        _ => return None,
    };
    Some(Color::from_unit(rgb, alpha))
}

fn hsl(h: f64, s: f64, l: f64) -> [f64; 3] {
    let a = s * l.min(1.0 - l);
    [0.0, 8.0, 4.0].map(|n| {
        let k = (n + h / 30.0) % 12.0;
        l - a * (k - 3.0).min(9.0 - k).clamp(-1.0, 1.0)
    })
}

/// Linear-light to sRGB transfer function.
fn gamma(v: f64) -> f64 {
    if v.abs() <= 0.003_130_8 {
        v * 12.92
    } else {
        v.signum() * (1.055 * v.abs().powf(1.0 / 2.4) - 0.055)
    }
}

fn mul(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2])
}

fn oklab(l: f64, a: f64, b: f64) -> [f64; 3] {
    let lms = [
        l + 0.396_337_777_4 * a + 0.215_803_757_3 * b,
        l - 0.105_561_345_8 * a - 0.063_854_172_8 * b,
        l - 0.089_484_177_5 * a - 1.291_485_548 * b,
    ]
    .map(|v| v * v * v);
    mul(
        [
            [4.076_741_662_1, -3.307_711_591_3, 0.230_969_929_2],
            [-1.268_438_004_6, 2.609_757_401_1, -0.341_319_396_5],
            [-0.004_196_086_3, -0.703_418_614_7, 1.707_614_701],
        ],
        lms,
    )
    .map(gamma)
}

/// CIE Lab (D50) to sRGB via Bradford-adapted XYZ.
fn lab(l: f64, a: f64, b: f64) -> [f64; 3] {
    let fy = (l + 16.0) / 116.0;
    let f = |t: f64| {
        if t * t * t > 216.0 / 24389.0 {
            t * t * t
        } else {
            (116.0 * t - 16.0) * 27.0 / 24389.0
        }
    };
    let xyz = [
        f(fy + a / 500.0) * 0.964_295_676_4,
        f(fy),
        f(fy - b / 200.0) * 0.825_104_602_5,
    ];
    mul(
        [
            [3.134_136_013_6, -1.617_386_322_9, -0.490_662_185_2],
            [-0.978_795_498_9, 1.916_254_374_6, 0.033_442_736_8],
            [0.071_955_381_2, -0.228_976_765_1, 1.405_386_019_4],
        ],
        xyz,
    )
    .map(gamma)
}

fn p3(v: [f64; 3]) -> [f64; 3] {
    let linear = v.map(|c| {
        if c.abs() <= 0.040_45 {
            c / 12.92
        } else {
            c.signum() * ((c.abs() + 0.055) / 1.055).powf(2.4)
        }
    });
    mul(
        [
            [1.224_940_176_3, -0.224_940_176_3, 0.0],
            [-0.042_056_954_7, 1.042_056_954_7, 0.0],
            [-0.019_637_554_6, -0.078_636_045_6, 1.098_273_600_2],
        ],
        linear,
    )
    .map(gamma)
}

/// CSS named colors, sorted for binary search.
const NAMED: [(&str, u32); 148] = [
    ("aliceblue", 0xF0_F8FF),
    ("antiquewhite", 0xFA_EBD7),
    ("aqua", 0x00_FFFF),
    ("aquamarine", 0x7F_FFD4),
    ("azure", 0xF0_FFFF),
    ("beige", 0xF5_F5DC),
    ("bisque", 0xFF_E4C4),
    ("black", 0x00_0000),
    ("blanchedalmond", 0xFF_EBCD),
    ("blue", 0x00_00FF),
    ("blueviolet", 0x8A_2BE2),
    ("brown", 0xA5_2A2A),
    ("burlywood", 0xDE_B887),
    ("cadetblue", 0x5F_9EA0),
    ("chartreuse", 0x7F_FF00),
    ("chocolate", 0xD2_691E),
    ("coral", 0xFF_7F50),
    ("cornflowerblue", 0x64_95ED),
    ("cornsilk", 0xFF_F8DC),
    ("crimson", 0xDC_143C),
    ("cyan", 0x00_FFFF),
    ("darkblue", 0x00_008B),
    ("darkcyan", 0x00_8B8B),
    ("darkgoldenrod", 0xB8_860B),
    ("darkgray", 0xA9_A9A9),
    ("darkgreen", 0x00_6400),
    ("darkgrey", 0xA9_A9A9),
    ("darkkhaki", 0xBD_B76B),
    ("darkmagenta", 0x8B_008B),
    ("darkolivegreen", 0x55_6B2F),
    ("darkorange", 0xFF_8C00),
    ("darkorchid", 0x99_32CC),
    ("darkred", 0x8B_0000),
    ("darksalmon", 0xE9_967A),
    ("darkseagreen", 0x8F_BC8F),
    ("darkslateblue", 0x48_3D8B),
    ("darkslategray", 0x2F_4F4F),
    ("darkslategrey", 0x2F_4F4F),
    ("darkturquoise", 0x00_CED1),
    ("darkviolet", 0x94_00D3),
    ("deeppink", 0xFF_1493),
    ("deepskyblue", 0x00_BFFF),
    ("dimgray", 0x69_6969),
    ("dimgrey", 0x69_6969),
    ("dodgerblue", 0x1E_90FF),
    ("firebrick", 0xB2_2222),
    ("floralwhite", 0xFF_FAF0),
    ("forestgreen", 0x22_8B22),
    ("fuchsia", 0xFF_00FF),
    ("gainsboro", 0xDC_DCDC),
    ("ghostwhite", 0xF8_F8FF),
    ("gold", 0xFF_D700),
    ("goldenrod", 0xDA_A520),
    ("gray", 0x80_8080),
    ("green", 0x00_8000),
    ("greenyellow", 0xAD_FF2F),
    ("grey", 0x80_8080),
    ("honeydew", 0xF0_FFF0),
    ("hotpink", 0xFF_69B4),
    ("indianred", 0xCD_5C5C),
    ("indigo", 0x4B_0082),
    ("ivory", 0xFF_FFF0),
    ("khaki", 0xF0_E68C),
    ("lavender", 0xE6_E6FA),
    ("lavenderblush", 0xFF_F0F5),
    ("lawngreen", 0x7C_FC00),
    ("lemonchiffon", 0xFF_FACD),
    ("lightblue", 0xAD_D8E6),
    ("lightcoral", 0xF0_8080),
    ("lightcyan", 0xE0_FFFF),
    ("lightgoldenrodyellow", 0xFA_FAD2),
    ("lightgray", 0xD3_D3D3),
    ("lightgreen", 0x90_EE90),
    ("lightgrey", 0xD3_D3D3),
    ("lightpink", 0xFF_B6C1),
    ("lightsalmon", 0xFF_A07A),
    ("lightseagreen", 0x20_B2AA),
    ("lightskyblue", 0x87_CEFA),
    ("lightslategray", 0x77_8899),
    ("lightslategrey", 0x77_8899),
    ("lightsteelblue", 0xB0_C4DE),
    ("lightyellow", 0xFF_FFE0),
    ("lime", 0x00_FF00),
    ("limegreen", 0x32_CD32),
    ("linen", 0xFA_F0E6),
    ("magenta", 0xFF_00FF),
    ("maroon", 0x80_0000),
    ("mediumaquamarine", 0x66_CDAA),
    ("mediumblue", 0x00_00CD),
    ("mediumorchid", 0xBA_55D3),
    ("mediumpurple", 0x93_70DB),
    ("mediumseagreen", 0x3C_B371),
    ("mediumslateblue", 0x7B_68EE),
    ("mediumspringgreen", 0x00_FA9A),
    ("mediumturquoise", 0x48_D1CC),
    ("mediumvioletred", 0xC7_1585),
    ("midnightblue", 0x19_1970),
    ("mintcream", 0xF5_FFFA),
    ("mistyrose", 0xFF_E4E1),
    ("moccasin", 0xFF_E4B5),
    ("navajowhite", 0xFF_DEAD),
    ("navy", 0x00_0080),
    ("oldlace", 0xFD_F5E6),
    ("olive", 0x80_8000),
    ("olivedrab", 0x6B_8E23),
    ("orange", 0xFF_A500),
    ("orangered", 0xFF_4500),
    ("orchid", 0xDA_70D6),
    ("palegoldenrod", 0xEE_E8AA),
    ("palegreen", 0x98_FB98),
    ("paleturquoise", 0xAF_EEEE),
    ("palevioletred", 0xDB_7093),
    ("papayawhip", 0xFF_EFD5),
    ("peachpuff", 0xFF_DAB9),
    ("peru", 0xCD_853F),
    ("pink", 0xFF_C0CB),
    ("plum", 0xDD_A0DD),
    ("powderblue", 0xB0_E0E6),
    ("purple", 0x80_0080),
    ("rebeccapurple", 0x66_3399),
    ("red", 0xFF_0000),
    ("rosybrown", 0xBC_8F8F),
    ("royalblue", 0x41_69E1),
    ("saddlebrown", 0x8B_4513),
    ("salmon", 0xFA_8072),
    ("sandybrown", 0xF4_A460),
    ("seagreen", 0x2E_8B57),
    ("seashell", 0xFF_F5EE),
    ("sienna", 0xA0_522D),
    ("silver", 0xC0_C0C0),
    ("skyblue", 0x87_CEEB),
    ("slateblue", 0x6A_5ACD),
    ("slategray", 0x70_8090),
    ("slategrey", 0x70_8090),
    ("snow", 0xFF_FAFA),
    ("springgreen", 0x00_FF7F),
    ("steelblue", 0x46_82B4),
    ("tan", 0xD2_B48C),
    ("teal", 0x00_8080),
    ("thistle", 0xD8_BFD8),
    ("tomato", 0xFF_6347),
    ("turquoise", 0x40_E0D0),
    ("violet", 0xEE_82EE),
    ("wheat", 0xF5_DEB3),
    ("white", 0xFF_FFFF),
    ("whitesmoke", 0xF5_F5F5),
    ("yellow", 0xFF_FF00),
    ("yellowgreen", 0x9A_CD32),
];

#[cfg(test)]
mod tests {
    use super::{Color, NAMED};

    fn css(s: &str) -> String {
        Color::parse(s).map_or("none".to_owned(), Color::to_css)
    }

    #[test]
    fn named_table_is_sorted_and_complete() {
        assert!(NAMED.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(css("RebeccaPurple"), "rgb(102, 51, 153)");
        assert_eq!(css("transparent"), "rgba(0, 0, 0, 0)");
    }

    #[test]
    fn legacy_and_modern_syntaxes_canonicalize_to_srgb() {
        for (input, want) in [
            ("#1234", "rgba(17, 34, 51, 0.267)"),
            ("#00000080", "rgba(0, 0, 0, 0.5)"),
            ("#ABCDEF", "rgb(171, 205, 239)"),
            ("rgb(1 2 3 / 50%)", "rgba(1, 2, 3, 0.5)"),
            ("rgba(300, -5, 10%, .25)", "rgba(255, 0, 26, 0.25)"),
            ("hsl(120, 100%, 25%)", "rgb(0, 128, 0)"),
            ("hsl(0.5turn 100% 50%)", "rgb(0, 255, 255)"),
            ("hwb(90 10% 10%)", "rgb(128, 230, 26)"),
            ("oklch(0.627955 0.257683 29.2339)", "rgb(255, 0, 0)"),
            ("lab(54.29 80.8 69.89)", "rgb(255, 0, 0)"),
            ("color(srgb 0 1 0 / 0.5)", "rgba(0, 255, 0, 0.5)"),
            ("color(display-p3 1 1 1)", "rgb(255, 255, 255)"),
        ] {
            assert_eq!(css(input), want, "{input}");
        }
    }

    #[test]
    fn malformed_colors_are_rejected() {
        for bad in [
            "",
            "#12",
            "#ggg",
            "#é1",
            "rgb(1,2)",
            "rgb(1 2 3",
            "rgb(1,2,3,4,5)",
            "rgb(nan 0 0)",
            "currentcolor",
            "bluish",
            "color()",
            "color(rec2020 1 1 1)",
        ] {
            assert_eq!(Color::parse(bad), None, "{bad:?}");
        }
    }
}
