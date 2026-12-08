"""Render the five archived main Section 5 comparison figures; needs the full paper checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory")
    args = parser.parse_args()
    root = args.project_root.resolve()
    manuscript = root / "PRIOR_NEW"
    prefix = "v2_figure/draft_current/"
    names = ("fig01_ig_epss", "fig02_ig_coverage", "fig03_normal_joint_marginal",
             "schools_options/C_coordinate_pairs", "fig07_lupus")
    # A similarly named PDF or a later candidate campaign is not the cited figure.
    tex = (manuscript/"draft_IMS.tex").read_text()
    tex = re.sub(r"\\begin\{comment\}.*?\\end\{comment\}", "", tex, flags=re.S)
    tex = re.sub(r"(?<!\\)%[^\n]*", "", tex)
    refs = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex))
    manifest = root/"figure_v2/section5_subsample_r50_20261124/manifest.json"
    digests = json.loads(manifest.read_text())["files"]
    for name in names:
        filename = name+".pdf"
        ref = prefix+filename
        if ref not in refs or hashlib.sha256((manuscript/ref).read_bytes()).hexdigest() != digests[filename]:
            raise ValueError(f"Current manuscript does not match the archived recipe for {name}")
    if not __debug__:
        raise RuntimeError("Run without -O: the paper renderers use input-validation assertions")
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    sys.path.insert(0, str(root/"v2/scripts"))
    import publish_section5_subsample as paper
    from matplotlib import pyplot as plt
    # Render from numeric inputs. Stage all panels first: no partially published set.
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        summary = paper.load()
        with plt.rc_context(paper.PAPER_STYLE):
            for name, render in zip(names[:3], (paper.epss, paper.loss, paper.midge)):
                fig = render(summary)
                fig.savefig(stage/(name+".pdf"))
                plt.close(fig)
        paper.prev.OUT = stage  # preview renderer writes only to this fresh directory
        paper.prev.main()
        out.mkdir(parents=True, exist_ok=False)
        for name in names:
            dest = out/(name+".pdf")
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(stage/dest.name, dest)


if __name__ == "__main__":
    main()
