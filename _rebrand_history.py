import subprocess, sys

result = subprocess.run(
    ['git', 'filter-repo',
     '--name-callback', 'return b"SOUH4IL-dev"',
     '--email-callback', 'return b"sohailkoutaya@gmail.com"',
     '--force'],
    cwd=r'c:\Users\pc\Desktop\SOUH4IL DEV Store\staging\SOUH4IL-Live-Cam',
    capture_output=True, text=True
)
print('STDOUT:', result.stdout)
print('STDERR:', result.stderr)
print('RC:', result.returncode)
sys.exit(result.returncode)
