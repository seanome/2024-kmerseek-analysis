"""Write every kmerseek v0.6.0 alphabet as residue classes, read from kmerseek's own source.

kmerseek v0.6.0 (commit defb2b072eace01bcb809e4dd525c0acf3de007e) defines its alphabets in
src/rust/alphabets.rs. Three of them, protein20, dayhoff6 and hp_lehninger2, are encoded by
the sourmash crate it depends on (sourmash 0.20.0). hp_lehninger2's classes are also in
alphabets.rs; dayhoff6's are only in sourmash (src/encodings.rs, DAYHOFFTABLE). This script
parses those two files and writes one row per class:

    alphabet  class_index  residues

Usage (run from anywhere; nothing in kmerseek is checked out or changed):

    git -C ~/code/kmerseek show defb2b0:src/rust/alphabets.rs > /tmp/alphabets.rs
    python -I extract_alphabets.py /tmp/alphabets.rs \
        ~/.cargo/registry/src/*/sourmash-0.20.0/src/encodings.rs alphabets_v060.tsv
"""

import hashlib
import re
import sys
from pathlib import Path

STANDARD = "ACDEFGHIKLMNPQRSTVWY"


def parse_kmerseek(source: str) -> dict[str, list[str]]:
    """Return {moltype: [class residues, ...]} for every alphabet kmerseek builds itself."""
    # Variant -> moltype name, from `Self::Variant => "name"` in to_moltype().
    variant_name = dict(re.findall(r'Self::(\w+) => "([a-z0-9_]+)"', source))
    # Variant -> static table, from partition(): `Self::Variant => &TABLE`.
    variant_table = dict(re.findall(r"Self::(\w+) => &([A-Z0-9_]+),", source))
    # *_CLUSTERS constants, possibly over several lines.
    clusters = {
        name: re.findall(r'"([A-Z]+)"', body)
        for name, body in re.findall(
            r"const ([A-Z0-9_]+_CLUSTERS): &\[&str\] =\s*&\[(.*?)\];", source, re.S
        )
    }
    tables: dict[str, list[str]] = {}
    for table, call in re.findall(
        r"static ([A-Z0-9_]+): LazyLock<HashMap<u8, u8>> =\s*LazyLock::new\(\|\| (.*?)\);",
        source,
        re.S,
    ):
        if call.startswith("build_reduced("):
            tables[table] = clusters[call[len("build_reduced(") : -1]]
        else:
            # build_hp / build_hpc / build_two_class: byte-string arguments are the classes.
            tables[table] = re.findall(r'b"([A-Z]+)"', call)
    out = {}
    for variant, table in variant_table.items():
        out[variant_name[variant]] = tables[table]
    return out


def parse_dayhoff(source: str) -> list[str]:
    """Return the six Dayhoff classes from sourmash's DAYHOFFTABLE, in letter order a-f."""
    block = source[source.index("static DAYHOFFTABLE") :]
    block = block[: block.index("});")]
    groups: dict[str, str] = {}
    for residue, letter in re.findall(r"\(b'([A-Z])', b'([a-z])'\)", block):
        groups[letter] = groups.get(letter, "") + residue
    return [groups[k] for k in sorted(groups)]


def check_partition(name: str, classes: list[str]) -> None:
    """Every standard residue in exactly one class; no other letters."""
    joined = "".join(classes)
    if sorted(joined) != sorted(STANDARD):
        raise ValueError(f"{name} is not a partition of the 20 residues: {classes}")


def main() -> None:
    kmerseek_rs, sourmash_rs, out_path = (Path(p) for p in sys.argv[1:4])
    kmerseek_src = kmerseek_rs.read_text()
    alphabets = {"protein20": list(STANDARD), "dayhoff6": parse_dayhoff(sourmash_rs.read_text())}
    alphabets.update(parse_kmerseek(kmerseek_src))
    # The alphabet list kmerseek itself reports, in its own order.
    order = re.findall(r'Self::\w+ => "([a-z0-9_]+)",', kmerseek_src)
    order = list(dict.fromkeys(order))
    missing = set(order) - set(alphabets)
    if missing:
        raise ValueError(f"no classes parsed for {sorted(missing)}")
    with out_path.open("w") as out:
        out.write("alphabet\tclass_index\tresidues\n")
        for name in order:
            classes = alphabets[name]
            check_partition(name, classes)
            size = int(re.search(r"(\d+)$", name).group(1))
            if len(classes) != size:
                raise ValueError(f"{name} has {len(classes)} classes")
            for i, residues in enumerate(classes):
                out.write(f"{name}\t{i}\t{residues}\n")
    for p in (kmerseek_rs, sourmash_rs):
        print(f"{p.name} sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    print(f"wrote {len(order)} alphabets to {out_path}")


if __name__ == "__main__":
    main()
