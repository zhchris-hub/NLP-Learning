"""依次运行本目录的五个离线复习实验，失败时停止并返回非零退出码。"""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    directory = Path(__file__).resolve().parent
    scripts = sorted(directory.glob('[0-9][0-9]_*.py'))
    for script in scripts:
        print(f'\n=== {script.name} ===', flush=True)
        result = subprocess.run([sys.executable, str(script)], check=False)
        if result.returncode:
            raise SystemExit(result.returncode)
    print(f'\nAll {len(scripts)} offline examples passed.')


if __name__ == '__main__':
    main()
