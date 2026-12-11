"""Read-only release checks, bounded to this repository; no network or fits."""
from pathlib import Path
import ast
import hashlib
import json
import os
import re

ROOT=Path(__file__).resolve().parents[1]
SKIP={'.git','.venv','__pycache__','build','dist','results','figures','.pytest_cache'}


def files():
    for base,dirs,names in os.walk(ROOT,followlinks=False):
        depth=len(Path(base).relative_to(ROOT).parts)
        if any((Path(base)/d).is_symlink() for d in dirs):
            raise ValueError('Symlink directory is not a portable release')
        dirs[:]=sorted(d for d in dirs if d not in SKIP and not d.endswith('.egg-info')) if depth<8 else []
        for name in sorted(names):
            if depth == 0 and name == '.git':
                continue  # A linked worktree stores its Git metadata in a pointer file.
            p=Path(base)/name
            if p.suffix in {'.pyc','.so','.o'}:continue
            if p.is_symlink():raise ValueError('Symlink is not a portable release file: '+str(p))
            yield p


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def function_parameters(path, name):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    definition = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == name)
    args = definition.args
    return {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
            if not arg.arg.startswith('_')}


def check(check_manifest=True):
    paths=list(files());names={p.relative_to(ROOT).as_posix() for p in paths}
    errors=[]
    for p in paths:
        rel=p.relative_to(ROOT).as_posix()
        # Paper reference PDFs and compressed CSVs are checked by both manifests.
        if rel.startswith("reproduction/reference/") and p.suffix in {".pdf",".gz"}:
            continue
        text=p.read_text(encoding='utf-8')
        # Split literals keep the check itself free of the forbidden paths.
        forbidden=['/ho'+'me/','/nf'+'s/','stats_'+'dept','/Users'+'/']
        if any(x in text for x in forbidden):errors.append('Machine-specific text: '+rel)
        if p.suffix=='.md':
            # CLI snippets are not Markdown links but must also run from the checkout.
            for name in re.findall(r'(?<![\w/])(?:examples|configs|plotting)/[\w./-]+\.(?:yaml|json|py|stan)\b',text):
                if not (ROOT/name).is_file():errors.append(f'Missing documented input: {rel} -> {name}')
            for target in re.findall(r'\]\(([^)]+)\)',text):
                if '://' in target or target.startswith('#'):continue
                target=target.split('#')[0]
                if not (p.parent/target).exists():errors.append(f'Broken link: {rel} -> {target}')
    inputs = {"midge":"nig","eight_schools":"eight_schools","lupus":"lupus"}
    if {p.name for p in (ROOT/"data").iterdir()} != {"README.md", *(k+".json" for k in inputs)}:
        errors.append("data/ should contain only the three observed inputs and README")
    for name,example in inputs.items():
        if json.loads((ROOT/"data"/(name+".json")).read_text()) != json.loads((ROOT/"examples"/example/"data.json").read_text()):
            errors.append("Observed example differs from data/: "+name)
    tree=ast.parse((ROOT/'priorlens/methods/registry.py').read_text())
    resolver=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='resolve_method')
    allowed=next(ast.literal_eval(n.value) for n in resolver.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='allowed' for t in n.targets))
    catalog=(ROOT/'docs/architecture.md').read_text(encoding='utf-8')
    for option in allowed:
        if '`'+option+'`' not in catalog:errors.append('Undocumented accepted option: '+option)
    compact_parameters = (
        function_parameters(ROOT/'priorlens/easy.py', 'epss')
        | function_parameters(ROOT/'priorlens/execution/compact.py', '_run_cells')
    )
    headings = set()
    for guide in ('preset.md', 'general.md'):
        content = (ROOT/'docs'/guide).read_text(encoding='utf-8')
        headings.update(re.findall(r'^#{2,3} `([a-z_][a-z0-9_]*)`$', content, re.MULTILINE))
    for option in sorted(compact_parameters - headings):
        errors.append('Undocumented compact parameter: '+option)
    for option in sorted(headings - compact_parameters):
        errors.append('Unknown compact parameter in documentation: '+option)
    if check_manifest:
        manifest=json.loads((ROOT/'release_manifest.json').read_text())['files']
        actual={p.relative_to(ROOT).as_posix():sha(p) for p in paths if p.name!='release_manifest.json'}
        if manifest!=actual:errors.append('Release manifest differs: regenerate intentionally after review')
    if errors:raise ValueError('\n'.join(errors))
    return dict(status='pass',files=len(names),method_keys=len(allowed),compact_parameters=len(compact_parameters), observed_inputs=len(inputs))


if __name__=='__main__':print(json.dumps(check(),indent=2))
