"""
批量索引脚本 - 支持中文路径
用法: venv\Scripts\python scripts/batch_index.py <目录> [--ext epub mobi pdf]
"""
import sys, time, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding='utf-8')

from tools.rag import index_book

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', help='扫描目录')
    parser.add_argument('--ext', nargs='+', default=['epub', 'mobi', 'azw3', 'pdf', 'docx'],
                        help='文件格式')
    parser.add_argument('--force', action='store_true', help='强制重建已有索引')
    parser.add_argument('--max-chunks', type=int, default=5000, help='超过此 chunk 数跳过，默认 5000')
    args = parser.parse_args()

    root = Path(args.directory)
    files = [f for ext in args.ext for f in root.rglob(f'*.{ext}')]
    print(f'找到 {len(files)} 个文件')

    ok, skip, fail = 0, 0, 0
    for i, f in enumerate(files, 1):
        print(f'[{i}/{len(files)}] {f.name[:50]}', flush=True)
        t0 = time.time()
        try:
            # 预检 chunk 数，超限跳过
            from tools.rag import _epub_to_text, _split_text, CHUNK_SIZE, CHUNK_OVERLAP
            if args.max_chunks > 0:
                suffix = f.suffix.lower()
                if suffix == '.epub':
                    preview_text = _epub_to_text(str(f))
                    est = len(_split_text(preview_text, CHUNK_SIZE, CHUNK_OVERLAP))
                    if est > args.max_chunks:
                        print(f'  跳过（{est} chunks > {args.max_chunks}）', flush=True); skip += 1; continue

            msg = index_book(str(f), force=args.force)
            if '已有索引' in msg:
                print(f'  跳过（已有）', flush=True); skip += 1
            else:
                print(f'  {msg[:60]}  ({time.time()-t0:.0f}s)', flush=True); ok += 1
        except Exception as e:
            print(f'  错误: {e}', flush=True); fail += 1

    print(f'\n完成: 新建 {ok} | 跳过 {skip} | 失败 {fail}')

if __name__ == '__main__':
    main()
