#!/usr/bin/env python3
"""Build the PHP test manifest and report how much of it the Rust suite covers.

  tools/spec.py extract <path-to-laravel-ai>   # writes spec/php-tests.tsv
  tools/spec.py status                         # matches Rust #[..test] fn names against it

A PHP test `test('it sends the prompt')` in tests/Feature/AgentFakeTest.php is
covered by a Rust test fn `it_sends_the_prompt` in tests/agent_fake.rs.
"""
import csv, os, re, sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "spec", "php-tests.tsv")
TEST_RE = re.compile(r"^\s*(?:test|it)\(\s*(['\"])(.*?)(?<!\\)\1", re.M)


def slug(name):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", name.lower())).strip("_")


def snake(stem):
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", stem).lower()


def area(rel):
    parts = rel.split("/")
    if parts[1] == "Feature" and len(parts) > 4 and parts[2] == "Providers":
        return "provider:" + parts[3]
    return parts[1].lower()


def rust_file(rel):
    parts = rel[len("tests/"):-len("Test.php")].split("/")
    if parts[0] == "Feature" and len(parts) > 3 and parts[1] == "Providers":
        return "tests/providers_%s/%s.rs" % (snake(parts[2]), snake(parts[-1]))
    if parts[0] == "Integration":
        return "tests/integration/%s.rs" % snake(parts[-1])
    return "tests/%s.rs" % snake(parts[-1])


def extract(src):
    rows = []
    for dirpath, _, files in os.walk(os.path.join(src, "tests")):
        for f in sorted(files):
            if not f.endswith("Test.php"):
                continue
            path = os.path.join(dirpath, f)
            rel = os.path.relpath(path, src)
            for m in TEST_RE.finditer(open(path, encoding="utf-8").read()):
                name = m.group(2).replace("\\'", "'")
                prefix = "it " if m.group(0).lstrip().startswith("it(") else ""
                rows.append((area(rel), rel, prefix + name, rust_file(rel), slug(prefix + name)))
    rows.sort()
    os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["area", "php_file", "php_test", "rust_file", "rust_fn"])
        w.writerows(rows)
    print("wrote %d tests to %s" % (len(rows), os.path.relpath(MANIFEST, ROOT)))


def rust_fns():
    """(file, fn) pairs for every test function, relative to the crate root."""
    found = set()
    fn_re = re.compile(r"#\[(?:laravel::|tokio::)?test[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:async\s+)?fn\s+(\w+)")
    for dirpath, _, files in os.walk(os.path.join(ROOT, "tests")):
        for f in files:
            if f.endswith(".rs"):
                path = os.path.join(dirpath, f)
                rel = os.path.relpath(path, ROOT)
                # A Rust fn can't start with a digit, so `_529_overloaded` covers "529 overloaded".
                found.update((rel, name.lstrip("_")) for name in fn_re.findall(open(path, encoding="utf-8").read()))
    return found


def status():
    have = rust_fns()
    totals = defaultdict(lambda: [0, 0])
    with open(MANIFEST) as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            t = totals[row["area"]]
            t[0] += 1
            t[1] += (row["rust_file"], row["rust_fn"]) in have
    done = sum(t[1] for t in totals.values())
    total = sum(t[0] for t in totals.values())
    for a, (n, ok) in sorted(totals.items()):
        print("%-30s %4d / %4d" % (a, ok, n))
    print("%-30s %4d / %4d" % ("TOTAL", done, total))


if __name__ == "__main__":
    {"extract": lambda: extract(sys.argv[2]), "status": status}[sys.argv[1]]()
