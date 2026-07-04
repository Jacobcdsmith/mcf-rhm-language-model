"""Build a custom character-level corpus for MCF/RHM training.

Downloads public-domain texts from Project Gutenberg and merges them
with tinyshakespeare.txt (and optionally local .txt files) into a
single combined_corpus.txt with train/val splits.

Edit SOURCES below to add/remove texts. Run:

    python build_corpus.py

Then point train.py or train_bpt.py at combined_corpus.txt.
"""

import os
import urllib.request
import urllib.error
import re
import sys


# ── Which texts to fetch ─────────────────────────────────────────────
# Each entry: (mirror_url, local_filename)
# Mirrors: https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt
#          or https://www.gutenberg.org/files/<id>/<id>-0.txt

SOURCES = [
    # ── Philosophy / Consciousness ──
    (219,  "nietzsche_zarathustra.txt"),              # Thus Spoke Zarathustra
    (4363, "nietzsche_beyond_good_evil.txt"),          # Beyond Good and Evil
    (2680, "marcus_aurelius_meditations.txt"),         # Meditations
    (1658, "epictetus_discourses.txt"),                # Enchiridion + Discourses

    # ── Occult / Hermetic / Ancient Knowledge ──
    (14209,"kybalion.txt"),                            # The Kybalion (Three Initiates)
    (15072,"corpus_hermeticum.txt"),                   # Corpus Hermeticum (G.R.S. Mead)
    (3277, "babylonian_creation.txt"),                 # Babylonian Legends of Creation
    (2033, "religion_babylonia_assyria.txt"),          # Religion of Babylonia and Assyria
    (28282,"egyptian_book_of_dead.txt"),               # Egyptian Book of the Dead (Budge)
    (28420,"egyptian_myth_legend.txt"),                 # Egyptian Myth & Legend (Mackenzie)

    # ── Poetry (Blake, Whitman, Dickinson) ──
    (574,  "blake_poems.txt"),                         # Songs of Innocence / Experience
    (1322, "whitman_leaves_of_grass.txt"),             # Leaves of Grass
    (12242,"dickinson_poems.txt"),                      # Emily Dickinson poems

    # ── More Shakespeare ──
    (1123, "shakespeare_hamlet.txt"),
    (1524, "shakespeare_macbeth.txt"),

    # ── Cosmic / Weird fiction ──
    (41445,"crowley_book_of_lies.txt"),                # Aleister Crowley
    (1000, "dostoevsky_notes_underground.txt"),        # Notes from Underground

    # ── H.P. Lovecraft / Cthulhu Mythos (Necronomicon source material) ──
    (68283,"lovecraft_call_of_cthulhu.txt"),            # The Call of Cthulhu
    (7349, "lovecraft_dunwich_horror.txt"),             # The Dunwich Horror
    (29765,"lovecraft_mountains_of_madness.txt"),       # At the Mountains of Madness
    (2148, "lovecraft_shadow_over_innsmouth.txt"),      # The Shadow Over Innsmouth
    (31469,"lovecraft_charles_dexter_ward.txt"),        # The Case of Charles Dexter Ward

    # ── Frequency / Vibration / Scientific ──
    (5001, "einstein_relativity.txt"),                 # Relativity (Einstein)
    (16967,"faraday_forces_of_nature.txt"),            # On the Various Forces of Nature (Faraday)
    (38878,"tesla_inventions.txt"),                     # The Inventions of Nikola Tesla
]


MIRROR_BASE = "https://www.gutenberg.org/files/{pid}/{pid}-0.txt"
MIRROR_BASE_ALT = "https://www.gutenberg.org/cache/epub/{pid}/pg{pid}.txt"

EXISTING = "tinyshakespeare.txt"            # always include
LOCAL_DIR = "local_corpus"                  # drop your own .txt files here
CLEANUP_EXTRAS = False                      # delete the downloaded files after joining


def _fetch(pid, fname, out_dir):
    """Download plaintext from Project Gutenberg, strip header/footer."""
    dst = os.path.join(out_dir, fname)
    if os.path.exists(dst):
        print(f"  [skip] {fname} already exists")
        return dst

    urls = [
        MIRROR_BASE.format(pid=pid),
        MIRROR_BASE_ALT.format(pid=pid),
    ]

    raw = None
    for url in urls:
        try:
            print(f"  fetch  {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "MCFCorpusBuilder/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            break
        except Exception as e:
            print(f"         failed ({e})")
            continue

    if raw is None:
        print(f"  [FAIL] could not fetch {fname}")
        return None

    # ── strip Gutenberg header / footer ──
    # Start after the first occurrence of a known marker
    markers = [
        r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK",
        r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK",
        r"\*END\*THE SMALL PRINT",
    ]
    start_pos = None
    for mk in markers:
        m = re.search(mk, raw, re.IGNORECASE)
        if m:
            start_pos = m.end()
            break

    if start_pos is not None:
        # consume to end of the START line so we don't leave trailing cruft
        nl = raw.find('\n', start_pos)
        if nl != -1:
            raw = raw[nl + 1:]
        else:
            raw = raw[start_pos:]

    # End before the last occurrence of a footer marker
    end_markers = [
        r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK",
        r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK",
    ]
    for mk in end_markers:
        m = re.search(mk, raw, re.IGNORECASE)
        if m:
            raw = raw[: m.start()]
            break

    # ── Minimal cleanup: collapse multiple blank lines, strip per-line whitespace ──
    lines = []
    for line in raw.splitlines():
        stripped = line.rstrip()
        if stripped == "":
            lines.append("")
        else:
            lines.append(stripped)

    # Collapse >2 consecutive blank lines to 2
    cleaned = []
    blanks = 0
    for ln in lines:
        if ln == "":
            blanks += 1
            if blanks <= 2:
                cleaned.append(ln)
        else:
            blanks = 0
            cleaned.append(ln)

    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(cleaned) + "\n")

    print(f"  -> {dst}  ({len(cleaned):,} lines)")
    return dst


def main():
    corpus_dir = "corpus_parts"
    os.makedirs(corpus_dir, exist_ok=True)

    # ── 1. Download remote sources ─────────────────────────────────
    fetched = []
    for pid, fname in SOURCES:
        path = _fetch(pid, fname, corpus_dir)
        if path:
            fetched.append(path)

    # ── 2. Always include tinyshakespeare ───────────────────────────
    if os.path.exists(EXISTING):
        fetched.append(EXISTING)
        print(f"  [local] {EXISTING}  ({os.path.getsize(EXISTING):,} B)")
    else:
        print(f"  [WARN] {EXISTING} not found — skipping")

    # ── 3. Include user's own .txt files ────────────────────────────
    if os.path.isdir(LOCAL_DIR):
        for fname in sorted(os.listdir(LOCAL_DIR)):
            if fname.endswith(".txt"):
                path = os.path.join(LOCAL_DIR, fname)
                fetched.append(path)
                print(f"  [local] {path}  ({os.path.getsize(path):,} B)")
    else:
        os.makedirs(LOCAL_DIR, exist_ok=True)
        print(f"  [info]  created '{LOCAL_DIR}/' — drop your own .txt files here")

    if not fetched:
        print("No sources collected. Aborting.")
        sys.exit(1)

    # ── 4. Concatenate into combined corpus ─────────────────────────
    output = "combined_corpus.txt"
    total_chars = 0
    with open(output, "w", encoding="utf-8") as out:
        for path in fetched:
            with open(path, encoding="utf-8") as fp:
                text = fp.read()
            out.write(text)
            if not text.endswith("\n"):
                out.write("\n")
            out.write("\n")  # blank separator between texts
            total_chars += len(text)

    print(f"\n  combined_corpus.txt  —  {total_chars:,} chars  —  {len(fetched)} sources")

    # ── 5. Simple train/val report ──────────────────────────────────
    with open(output, encoding="utf-8") as f:
        full = f.read()
    n = int(0.9 * len(full))
    print(f"  train: {n:,} chars  |  val: {len(full) - n:,} chars")
    print(f"\nReady. Point train.py / train_bpt.py at  {output}")

    # ── 6. Cleanup intermediate files (optional) ────────────────────
    if CLEANUP_EXTRAS:
        for path in fetched:
            if path != EXISTING and os.path.dirname(path) == corpus_dir:
                os.remove(path)
        try:
            os.rmdir(corpus_dir)
        except OSError:
            pass
        print("  (cleaned up intermediate download files)")


if __name__ == "__main__":
    main()
