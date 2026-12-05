import os, sys

repo = r'c:\Users\pc\Desktop\SOUH4IL DEV Store\staging\SOUH4IL-Live-Cam'
skip_dirs = {'.git', 'node_modules', '__pycache__', '.venv', 'venv'}
text_exts = {'.py','.js','.ts','.html','.md','.txt','.json','.yml','.yaml',
             '.cfg','.ini','.toml','.rst','.sh','.bat','.ps1','.css','.scss',
             '.jsx','.tsx','.vue','.xml','.env','.example','.gitignore',
             '.gitattributes','.editorconfig','.lock'}

# Additional replacements to cover lowercase and URL variants missed in pass 1
replacements = [
    # HF repo path (hacksider/deep-live-cam already converted to SOUH4IL-dev/deep-live-cam by earlier pass)
    ('SOUH4IL-dev/deep-live-cam', 'SOUH4IL-dev/SOUH4IL-Live-Cam'),
    # Remaining lowercase in comments/text
    ('deep-live-cam', 'SOUH4IL-Live-Cam'),
]

changed = []
for root, dirs, files in os.walk(repo):
    dirs[:] = [d for d in dirs if d not in skip_dirs]
    for fname in files:
        if fname.startswith('_rebrand_'):
            continue
        ext = os.path.splitext(fname)[1].lower()
        no_ext_names = {'license', 'makefile', 'dockerfile', 'readme',
                        'contributing', 'changelog', 'authors', 'notice',
                        'copying', 'credits'}
        fpath = os.path.join(root, fname)
        if ext not in text_exts and fname.lower() not in no_ext_names:
            continue
        try:
            with open(fpath, 'r', encoding='utf-8', errors='strict') as f:
                content = f.read()
        except (UnicodeDecodeError, PermissionError):
            continue
        new_content = content
        for old, new in replacements:
            new_content = new_content.replace(old, new)
        if new_content != content:
            with open(fpath, 'w', encoding='utf-8') as f:
                f.write(new_content)
            changed.append(fpath)

print(f'Modified {len(changed)} files:')
for p in changed:
    print(' ', p)
