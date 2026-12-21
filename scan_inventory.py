"""Reproducible inventory scan + offline analysis, with no LLM/API calls."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--kind',choices=['all','background','sticker','stamp'],default='all')
    p.add_argument('--replay',type=Path,help='Only analyze existing screenshots; no device connection')
    p.add_argument('--capture-only',action='store_true')
    args=p.parse_args()
    if args.replay:
        folder=args.replay
    else:
        from tools.collect_inventory_pages import main as capture
        folder=capture(['--config',str(args.config),'--kind',args.kind])
    if not args.capture_only:
        from analyze_inventory_pages import main as analyze
        analyze([str(folder),'--config',str(args.config)])


if __name__=='__main__':main()
