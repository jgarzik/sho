# Document engine interfaces

The document engine consists of three standalone `shomado` WebAssembly
components with no external dependencies under `wasm/dom`, `wasm/html`, and `wasm/css`. Build
and instantiate `wasm/dom` first, then link `wasm/html` and `wasm/css` against
the `"dom"` instance inside one `shoken::Store`.

- `shomado_dom.wasm` has no imports and owns all document trees, attributes,
  interned strings, character data, live ranges, iterators, shadow roots,
  mutation observer queues, custom-element reactions, and event paths.
- `shomado_html.wasm` imports mutable `"dom"` operations and implements the
  [WHATWG HTML](https://html.spec.whatwg.org/multipage/parsing.html)
  tokenizer and iterative tree builder without owning a duplicate DOM tree.
- `shomado_css.wasm` imports read-only `"dom"` operations and owns editable
  stylesheets, Selectors Level 4 matching, cascade resolution, `@property`
  registration, and bounded DOM-revision computed-style caching.
- Guest calls never invoke JavaScript. The embedding driver owns script
  execution, JS wrapper lifetime, and delivery of queued observers, slot
  changes, and custom-element reactions.

On native Rust targets (`rlib`), `shomado-dom` exposes split immutable
`DomRead` (`&self`) and mutable `DomMut` (`&mut self`) traits in
`wasm/dom/src/peer.rs` with zero `thread_local!` state, allowing concurrent
multi-core reads over a shared `&Dom` alongside single-writer `&mut Dom` tree
construction.

## Shared staging and error conventions

Every guest exchanges UTF-8 payloads through bounded module-local staging
buffers (never raw pointers across linear memories):

- **Word staging (fast path):** `*_stage_reset` reserves capacity and clears
  the input buffer (`dom_stage_reset(slot, cap)`, `html_stage_reset(cap)`,
  `css_stage_reset(cap)`), `*_push_u64` appends 1–8 little-endian bytes
  (`dom_push_u64(slot, word, len)`, `html_push_u64(word, len)`,
  `css_push_u64(word, len)`), and `*_pull_u64(offset)` reads 8 little-endian
  bytes from the output buffer (`*_read_len()` reports the output byte length).
- **Byte convenience:** `*_stage` (passing `-1` to clear) and `*_byte(idx)`
  stage or read one byte at a time.
- **Error codes and diagnostics:** Negative `i64` returns report errors: `-1`
  (stale handle), `-2` (hierarchy violation), `-3` (resource limit), `-4`
  (missing entry), and `-5` (invalid argument or UTF-8). Call
  `*_last_error_len()` and `*_last_error_byte(idx)` to read the diagnostic
  message for the most recent error.

## DOM guest (`wasm/dom`)

Positive `i64` node handles pack a 31-bit non-zero generation counter above a
dense 32-bit slot index (`0` means absent). Detached subtrees stay live until
freed with `dom_free`. Element names and attributes share a reference-counted
`StringPool` that reclaims dead keys immediately on mutation or free.

- **Staging slots:** Slot `0` carries tag names, character data, attribute
  lookup keys, and mutation values; slot `1` carries attribute values for
  `dom_set_attr`. `dom_push_u64` appends 1–8 little-endian bytes;
  `dom_decode_utf16(slot)` converts staged UTF-16LE into UTF-8 (rejecting
  unpaired surrogates), and `dom_encode_utf16()` converts the output buffer
  back to UTF-16LE and returns its code-unit length. Internal storage is UTF-8
  with UTF-16 offsets at range boundaries. Linked `html` and `css` guests reuse
  `"dom"`'s staging slots and output buffer, so embedders must finish staged
  `dom_*` sequences before calling `html_feed` or `css_get`.
- **Tree and data operations:** `dom_create(kind, ns)`, `dom_attach(host,
  mode)` (`0` template content, `1` open shadow root, `2` closed shadow root),
  `dom_insert(parent, child, before)`, `dom_replace(parent, child, old)`,
  `dom_remove(node)`, `dom_adopt(doc, node)`, `dom_free(node)`,
  `dom_clone(node, deep)`, `dom_set_data(node)`, `dom_append_data(node)`
  (O(chunk) append for streaming text merges), `dom_set_attr(node, mode)` (`0`
  set, `1` remove, `2` silent parser init), `dom_set_state(node, mask)`, and
  `dom_live_count()`.
- **Scalar and text reads:** `dom_get(node, key)` reads keys `0..=15` (`kind`,
  `namespace`, `parent`, `first_child`, `last_child`, `prev_sibling`,
  `next_sibling`, `owner_document`, `shadow_root`, `template_content`,
  `state`, `host`, `lifetime_root`, `assigned_slot`, `attr_count`,
  `shadow_closed`). `dom_read(node, key)` fills the output buffer for `-1`
  (`textContent`), `0` (name), `1` (data), `2` (staged attribute value), `3`
  (HTML serialization), `4` (html5lib tree dump), and `5 + 2*i` / `5 + 2*i + 1`
  (indexed attribute name/value). `dom_revision()` and `dom_change(rev)` expose
  the mutation revision feed for CSS cache invalidation.
- **Live DOM state:** `dom_range`, `dom_boundary` (`0..=3`), `dom_iterator`,
  `dom_next`, and `dom_release` track live ranges (enforcing tree order) and
  iterators, automatically updating or retiring them on removal and `dom_free`.
  `dom_watch`, `dom_record` (`0..=10`), `dom_flat`, `dom_event`,
  `dom_slot_change`, and `dom_reaction` expose bounded observer, slot-change,
  and custom-element reaction queues.

## HTML guest (`wasm/html`)

### Tokenizer

Stage the last start tag followed by the HTML input and call
`html_tokenize(mode, last_len)`. Modes `0..=5` select `Data`, `RCDATA`,
`RAWTEXT`, `ScriptData`, `CDATA`, and `PlainText`. Named character references
resolve in O(log N) time against the compile-time sorted table in
`wasm/html/src/entities.rs` (regenerate with `python3 wasm/html/entities.py`).

### Tree builder

Stage an optional fragment context tag (empty for a full document; `"svg tag"`
or `"math tag"` for foreign fragments) and call `html_begin(flags)` (`1`
scripting, `2` element pauses, `4` disable encoding prescan). `html_begin`
returns the root DOM handle.

Feed chunks with `html_feed(doc, flags)` (`1` EOF, `2` `document.write`
prepend ahead of buffered bytes). Return codes `0..=3` mean need more input,
done, paused, and transcode required. `html_info(doc, key)` queries `0` (pause
node handle), `1` (quirks mode `0..=2`), and `2` (detected encoding name in
the output buffer). Encoding prescan detects UTF-16 BOMs immediately and scans
`<meta charset>` / `<meta http-equiv="content-type">` within the first 1,024
bytes.

Before feeding the first chunk, `html_filter(doc, is_attr)` registers blocked
element subtrees (`0`) or attribute names (`1`) to drop during parsing. These
filters are structural helpers and do not constitute a full HTML sanitizer.
Free parsers with `html_free(doc)` and DOM trees separately with `dom_free`.

## CSS guest (`wasm/css`)

Stage UTF-8 CSS input and call `css_parse()` to obtain a stylesheet handle.
`css_edit(sheet, index, delete)` atomically inserts or removes a top-level
rule; `css_rule(sheet, index)` returns the rule count (`-1`) or rule text.
`css_adopt(sheet, other, origin)` links a constructed sheet at user-agent
(`0`), user (`1`), or author (`2`) origin (`-1` detaches; adopted sheets
cannot be freed while linked). `css_register(sheet, inherits)` registers a
typed `@property` staged as `"--name\n<syntax>\ninitial"`.

`css_matches(node, scope)` evaluates a staged Selectors Level 4 selector using
a shared work budget across `:has()`, `:is()`, `:where()`, and `:not()`
sub-evaluations. `css_environment(sheet, scope, width, container)` sets the
default scope and viewport/container widths. `css_get(sheet, node)` computes a
staged property name using a compile-time property table, bounded `var()`
expansion steps, `:root`-based `rem` resolution, and a bounded per-node style
cache invalidated from `dom_revision()` / `dom_change()`;
`css_get_pseudo(sheet, node, pseudo)` computes the same for a pseudo-element
(`1..=4`). `css_clear_cache`, `css_unsupported`, `css_free`, and
`css_live_count` manage cache and lifetime.

`css_viewport(sheet, width, height)` sets both viewport axes for media queries
and viewport units. `css_ua_sheet()` returns a new sheet holding the default
user-agent stylesheet (`wasm/css/src/ua.css`); adopt it at origin `0`.
Presentational attributes such as `width`, `bgcolor`, and `cellpadding`
participate as author declarations below every author rule.

Bulk reads avoid one string round trip per property. Stage newline-separated
longhand names and call `css_property_set()` to obtain a set handle (release it
with `css_property_set_free`). `css_styles(sheet, node, pseudo, set)` then
writes a `[tag: u8][len: u16 le][value]` record for each property whose computed
value is not initial, where `tag` is the position in the set. Records are
canonical: elements with equal styles produce equal bytes, so a consumer can
intern whole styles. `pseudo` selects the element (`0`), `::before` (`1`),
`::after` (`2`), `::marker` (`3`), or `::placeholder` (`4`), and `-4` reports
that no rule styles the pseudo-element.

Declarations are validated when parsed, so an unknown keyword or malformed
shorthand never shadows the supported fallback written before it. Dropped
declarations and at-rules increment `css_unsupported` without trapping.
Computed lengths are pixels; percentages that need layout stay symbolic, as in
`calc(50% - 10px)`. Keywords, function names, and units compute to lower case;
strings, URLs, `[line names]`, and other names chosen by the author keep
theirs. Not implemented: `counter()`, `@import`, `@font-face`,
animations, and vertical writing modes.

## Compliance fixtures

`tests/document.rs` compiles and links all three release `.wasm` guests inside
`shoken::Store` and verifies:

- Hash-locked upstream `html5lib-tests` tokenizer fixtures and WPT HTML5
  tree-construction fixtures (`tests/document/manifest`, fetched via
  `tests/document/fetch.py` into `~/.cache/sho/document` with retry/backoff;
  set `SHO_OFFLINE=1` to require a warm cache), framed by
  `tests/document/cases.py` and checked against `tests/document/tokens.fail`
  and `tests/document/trees.fail`. Non-scripted tree fixtures run both whole
  and 1-byte chunked; the `scripted_*.dat` fixtures require a script driver
  and run with live JS execution in `websho/tests/browser_e2e.rs` rather than
  standalone parser runs.
- Pinned WPT `resources/testharness.js` execution on `shojs`.
- Randomized DOM mutation and incremental CSS restyle stress suites, plus
  Chromium computed-value goldens (`tests/document/style.html` and
  `tests/document/style.golden`, refreshable with
  `python3 tests/document/goldens.py`).
