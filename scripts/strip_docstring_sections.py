"""repo_stripped 디렉토리의 Python 파일에서 Args/Returns/Raises/Yields 섹션을 제거."""
import re
import sys
from pathlib import Path

HEADER_RE = re.compile(r'^([ \t]+)(Args|Returns|Raises|Yields):[ \t]*$')


def strip_docstring_sections(src: str) -> str:
    lines = src.splitlines(keepends=True)
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = HEADER_RE.match(line.rstrip('\n\r'))
        if not m:
            result.append(line)
            i += 1
            continue
        # 섹션 헤더 + 내용 라인 전부 스킵
        section_indent = len(m.group(1))
        i += 1
        pending_blanks: list[str] = []
        while i < len(lines):
            cur_raw = lines[i]
            cur = cur_raw.rstrip('\n\r')
            if not cur.strip():
                pending_blanks.append(cur_raw)
                i += 1
            else:
                cur_indent = len(cur) - len(cur.lstrip())
                if cur_indent > section_indent:
                    # 섹션 내용 라인이지만 docstring 닫는 """ 포함 여부 확인
                    # (예: `            more."""` 처럼 내용 끝에 """ 붙은 경우)
                    tq_idx = cur_raw.find('"""')
                    if tq_idx >= 0:
                        # """ 부터 줄 끝까지만 유지 (닫는 따옴표 보존)
                        result.append(cur_raw[tq_idx:])
                        i += 1
                        pending_blanks.clear()
                        break
                    pending_blanks.clear()
                    i += 1
                else:
                    # 섹션 종료 — 빈 줄 버퍼 버리고 현재 라인은 외부 루프에서 처리
                    pending_blanks.clear()
                    break
    return ''.join(result)


def process_dir(root: Path, dry_run: bool = False) -> int:
    py_files = [p for p in root.rglob('*.py')
                if '__pycache__' not in p.parts]
    changed = 0
    for path in sorted(py_files):
        src = path.read_text(encoding='utf-8', errors='ignore')
        new_src = strip_docstring_sections(src)
        if new_src != src:
            changed += 1
            if dry_run:
                print(f'  [dry] {path.relative_to(root)}')
            else:
                path.write_text(new_src, encoding='utf-8')
                print(f'  [ok]  {path.relative_to(root)}')
    return changed


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('target', type=Path, help='repo_stripped 디렉토리 경로')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    n = process_dir(args.target, dry_run=args.dry_run)
    mode = '[dry-run] ' if args.dry_run else ''
    print(f'\n{mode}변경된 파일: {n}개')
