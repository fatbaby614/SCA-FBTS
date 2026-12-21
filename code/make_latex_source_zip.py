"""
Build the LaTeX source archive for submission.

Packages only what is needed to recompile main.tex and supplementary.tex:
two .tex files, the shared bibliography, elsarticle.cls, the four referenced
figure PDFs, and a README. Everything lands under a single top-level folder so
that unzipping in the editorial system cannot scatter files.

Intermediate-only: the staging directory is created under the system temp folder
and removed afterwards. Only the final .zip is written into the paper directory.
"""
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(os.environ.get(
    'SLEEP_PAPER_DIR',
    r'd:\THWork\Sleep-algorithms\paper\SleepMedicine'))
STAGE_NAME = os.environ.get(
    'SLEEP_ZIP_STAGE_NAME', 'SCA-FBTS_LaTeX_source')
TEX_FILES = ["main.tex", "supplementary.tex"]
BIB_FILES = ["references.bib"]
# Figure files are already named Figure_1.pdf .. Figure_4.pdf in the
# Sleep Medicine: X directory (Elsevier asks for a Figure_N naming
# convention). The working directory of the original submission uses
# different names, so the mapping is kept configurable.
FIGURES = [
    # (source name in the working directory, name inside the archive)
    ("Figure_1.pdf", "Figure_1.pdf"),
    ("Figure_2.pdf", "Figure_2.pdf"),
    ("Figure_3.pdf", "Figure_3.pdf"),
    ("Figure_4.pdf", "Figure_4.pdf"),
]
EXTRA = ["latex_source_README.txt"]


def resolve_cls() -> Path:
    """Locate elsarticle.cls via kpsewhich; fall back to a known TeX Live path."""
    import shutil as sh
    import subprocess

    found = sh.which("kpsewhich")
    if found:
        out = subprocess.run(
            [found, "elsarticle.cls"], capture_output=True, text=True
        ).stdout.strip()
        if out and Path(out).is_file():
            return Path(out)
    for base in (r"d:\texlive", r"c:\texlive"):
        root = Path(base)
        if root.is_dir():
            hits = list(root.rglob("elsarticle.cls"))
            if hits:
                return hits[0]
    raise FileNotFoundError("elsarticle.cls not found")


def main() -> None:
    stage = Path(tempfile.gettempdir()) / STAGE_NAME
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "figures").mkdir(parents=True)

    for name in TEX_FILES:
        src = PAPER / name
        if not src.is_file():
            raise FileNotFoundError(src)
        text = src.read_text(encoding="utf-8")
        for old_name, new_name in FIGURES:
            text = text.replace(f"figures/{old_name}", f"figures/{new_name}")
        (stage / name).write_text(text, encoding="utf-8")

    for name in BIB_FILES + EXTRA:
        src = PAPER / name
        if not src.is_file():
            raise FileNotFoundError(src)
        dst_name = "README.txt" if name == "latex_source_README.txt" else name
        shutil.copy2(src, stage / dst_name)

    for src_name, dst_name in FIGURES:
        src = PAPER / "figures" / src_name
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy2(src, stage / "figures" / dst_name)

    cls_src = resolve_cls()
    shutil.copy2(cls_src, stage / "elsarticle.cls")
    print(f"elsarticle.cls <- {cls_src}")

    out_zip = PAPER / f"{STAGE_NAME}.zip"
    if out_zip.exists():
        out_zip.unlink()

    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage.parent))

    with zipfile.ZipFile(out_zip) as z:
        entries = z.namelist()
        bad = z.testzip()
        print(f"\nwrote {out_zip}")
        print(f"  entries      = {len(entries)}")
        print(f"  integrity    = {'OK' if bad is None else f'CORRUPT at {bad}'}")
        print(f"  size         = {out_zip.stat().st_size:,} bytes")
        print("  contents:")
        for e in entries:
            print(f"    {e}")

    shutil.rmtree(stage)
    print(f"\nstaging dir removed: {stage}")


if __name__ == "__main__":
    main()