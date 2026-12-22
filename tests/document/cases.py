"""Frame pinned fixture cases without dropping NULs or trailing newlines."""
import json
from pathlib import Path
import re
import struct
import subprocess
import sys


def files(prefix):
    paths = subprocess.check_output(
        [sys.executable, Path(__file__).with_name("fetch.py"), prefix], text=True
    )
    for line in paths.splitlines():
        name, path = line.split(" ", 1)
        yield Path(name).stem, Path(path).read_bytes()


def case(*items):
    for s in items:
        b = s.encode("utf8", "surrogatepass")
        sys.stdout.buffer.write(struct.pack("<I", len(b)) + b)


def field(s):
    if s is None:
        return "-"
    return str(len(s.encode("utf8", "surrogatepass"))) + ":" + s


def tokens():
    modes = ["Data", "RCDATA", "RAWTEXT", "Script data", "CDATA section", "PLAINTEXT"]
    for name, data in files("tokenizer/"):
        for i, t in enumerate(json.loads(data).get("tests", [])):

            def decode(s):
                if t.get("doubleEscaped") and isinstance(s, str):
                    return re.sub(r"\\u(....)", lambda m: chr(int(m[1], 16)), s)
                return s

            out = ""
            for kind, *args in t["output"]:
                if kind == "StartTag":
                    out += "S" + field(decode(args[0]))
                    for k, v in sorted(args[1].items()):
                        out += field(decode(k)) + field(decode(v))
                    out += "/" if len(args) == 3 and args[2] else ">"
                elif kind == "DOCTYPE":
                    out += (
                        "D"
                        + "".join(field(decode(x)) for x in args[:3])
                        + str(int(args[3]))
                    )
                else:
                    out += {
                        "Character": "T",
                        "Comment": "C",
                        "EndTag": "E",
                        "ProcessingInstruction": "P",
                    }[kind]
                    out += "".join(field(decode(x)) for x in args)
            for mode in t.get("initialStates", ["Data state"]):
                m = modes.index(mode.removesuffix(" state"))
                case(
                    f"{name}/{i}/{m}",
                    str(m) + t.get("lastStartTag", ""),
                    decode(t["input"]),
                    out,
                )


def trees(scripted=False):
    for name, data in files("html/syntax/parsing/resources/"):
        if name.startswith("scripted_") != scripted:
            continue
        for i, block in enumerate(re.split(rb"(?:^|\n)#data\n", data)[1:]):
            src, rest = (b"\n" + block).split(b"\n#errors\n", 1)
            header, tree = rest.split(b"#document\n", 1)
            frag = (
                header.split(b"#document-fragment\n")[-1].strip()
                if b"#document-fragment\n" in header
                else b""
            )
            case(
                f"{name}/{i}",
                str(int(b"#script-on" in header)) + frag.decode(),
                src[1:].decode(),
                tree.split(b"\n#description\n")[0].decode().rstrip("\n"),
            )


if sys.argv[1] == "tokens":
    tokens()
elif sys.argv[1] == "scripted":
    trees(scripted=True)
else:
    trees(scripted=False)
