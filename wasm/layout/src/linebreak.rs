//! Soft wrap opportunities: the subset of Unicode line breaking (UAX #14)
//! that matters without dictionaries.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Space,
    /// Zero-width space: always breaks after.
    ZeroWidth,
    /// Glue: never breaks on either side.
    Glue,
    /// Combining mark or joiner: attaches to the character before it.
    Combining,
    Ideograph,
    /// Small kana and iteration marks: no break before.
    NonStarter,
    Open,
    Close,
    Hyphen,
    /// Break after, such as a dash or soft hyphen.
    After,
    EmDash,
    Question,
    Ellipsis,
    Digit,
    Object,
    Other,
}

fn class(c: char) -> Class {
    match c {
        ' '
        | '\t'
        | '\n'
        | '\r'
        | '\u{C}'
        | '\u{1680}'
        | '\u{2000}'..='\u{2006}'
        | '\u{2008}'..='\u{200A}'
        | '\u{205F}'
        | '\u{3000}' => Class::Space,
        '\u{200B}' => Class::ZeroWidth,
        '\u{A0}' | '\u{202F}' | '\u{2007}' | '\u{2060}' | '\u{FEFF}' | '\u{2011}' => Class::Glue,
        '\u{300}'..='\u{36F}'
        | '\u{200D}'
        | '\u{1AB0}'..='\u{1AFF}'
        | '\u{20D0}'..='\u{20FF}'
        | '\u{FE00}'..='\u{FE0F}'
        | '\u{1F3FB}'..='\u{1F3FF}'
        | '\u{3099}'
        | '\u{309A}' => Class::Combining,
        '(' | '[' | '{' | '\u{2018}' | '\u{201C}' | '\u{AB}' | '\u{3008}' | '\u{300A}'
        | '\u{300C}' | '\u{300E}' | '\u{3010}' | '\u{3014}' | '\u{FF08}' | '\u{FF3B}'
        | '\u{FF5B}' => Class::Open,
        ')' | ']' | '}' | '!' | ',' | '.' | ':' | ';' | '/' | '\u{2019}' | '\u{201D}'
        | '\u{BB}' | '\u{3001}' | '\u{3002}' | '\u{3009}' | '\u{300B}' | '\u{300D}'
        | '\u{300F}' | '\u{3011}' | '\u{3015}' | '\u{FF01}' | '\u{FF09}' | '\u{FF0C}'
        | '\u{FF0E}' | '\u{FF1A}' | '\u{FF1B}' | '\u{FF1F}' | '\u{FF3D}' | '\u{FF5D}' => {
            Class::Close
        }
        '?' => Class::Question,
        '\u{2026}' => Class::Ellipsis,
        '-' => Class::Hyphen,
        '\u{AD}' | '\u{2010}' | '\u{2012}' | '\u{2013}' => Class::After,
        '\u{2014}' => Class::EmDash,
        '0'..='9' => Class::Digit,
        '\u{FFFC}' => Class::Object,
        '\u{3005}'
        | '\u{303B}'
        | '\u{3041}'
        | '\u{3043}'
        | '\u{3045}'
        | '\u{3047}'
        | '\u{3049}'
        | '\u{3063}'
        | '\u{3083}'
        | '\u{3085}'
        | '\u{3087}'
        | '\u{309D}'
        | '\u{309E}'
        | '\u{30A1}'
        | '\u{30A3}'
        | '\u{30A5}'
        | '\u{30A7}'
        | '\u{30A9}'
        | '\u{30C3}'
        | '\u{30E3}'
        | '\u{30E5}'
        | '\u{30E7}'
        | '\u{30FB}'..='\u{30FE}' => Class::NonStarter,
        '\u{2E80}'..='\u{A4CF}'
        | '\u{AC00}'..='\u{D7A3}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{FF10}'..='\u{FF9F}'
        | '\u{1F000}'..='\u{1FAFF}'
        | '\u{20000}'..='\u{3FFFF}' => Class::Ideograph,
        _ => Class::Other,
    }
}

/// Whether `c` belongs to a script that wraps between any two characters.
pub fn is_cjk(c: char) -> bool {
    matches!(class(c), Class::Ideograph | Class::NonStarter)
}

/// Calls `found` with each byte offset where `text` may wrap, in order.
/// Offset zero and the end are never reported.
pub fn opportunities(text: &str, mut found: impl FnMut(usize)) {
    let mut chars = text.char_indices();
    let Some((_, first)) = chars.next() else {
        return;
    };
    // `prev` skips combining marks; `raw` is the character just before.
    let (mut before, mut prev, mut raw) = (Class::Space, class(first), first);
    for (i, c) in chars {
        let next = class(c);
        if next == Class::Combining {
            raw = c;
            continue;
        }
        let allowed = raw != '\u{200D}'
            && match (prev, next) {
                (_, Class::Space | Class::ZeroWidth) => false,
                (Class::Space | Class::ZeroWidth, _) => true,
                (Class::Glue, _) | (_, Class::Glue) => false,
                (Class::Object, _) | (_, Class::Object) => true,
                (Class::Open, _) => false,
                (_, Class::Close | Class::Question | Class::NonStarter | Class::Ellipsis) => false,
                (_, Class::Hyphen | Class::After) => false,
                // A minus sign binds to its number; `A-1` does not.
                (Class::Hyphen, Class::Digit) => {
                    matches!(before, Class::Digit | Class::Other)
                }
                (Class::Hyphen, _) => before != Class::Space,
                (Class::After | Class::EmDash, _) => next != Class::EmDash,
                (Class::Question, _) => true,
                (_, Class::EmDash) => true,
                (Class::Ideograph | Class::NonStarter, _) | (_, Class::Ideograph) => true,
                _ => false,
            };
        if allowed {
            found(i);
        }
        (before, prev, raw) = (prev, next, c);
    }
}

#[cfg(test)]
mod tests {
    use super::opportunities;

    fn wrap(text: &str) -> String {
        let (mut out, mut last) = (String::new(), 0);
        opportunities(text, |i| {
            out.push_str(&text[last..i]);
            out.push('|');
            last = i;
        });
        out + &text[last..]
    }

    #[test]
    fn breaks_follow_spaces_hyphens_and_ideographs() {
        for (text, want) in [
            ("a  b", "a  |b"),
            ("well-known -5 A-1", "well-|known |-5 |A-|1"),
            ("(a) \"b\", c.", "(a) |\"b\", |c."),
            ("a\u{A0}b", "a\u{A0}b"),
            ("x\u{200B}y", "x\u{200B}|y"),
            (
                "\u{65E5}\u{672C}\u{3002}\u{8A9E}",
                "\u{65E5}|\u{672C}\u{3002}|\u{8A9E}",
            ),
            ("a\u{FFFC}b", "a|\u{FFFC}|b"),
            ("http://a.b/c?d", "http://a.b/c?|d"),
            ("e\u{301}\u{301} f", "e\u{301}\u{301} |f"),
            ("\u{1F468}\u{200D}\u{1F469}", "\u{1F468}\u{200D}\u{1F469}"),
        ] {
            assert_eq!(wrap(text), want);
        }
    }
}
