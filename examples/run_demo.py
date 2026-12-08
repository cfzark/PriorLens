"""Run one small public epss tutorial. No historical presets or production jobs."""
from pathlib import Path
import argparse
from priorlens import epss

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    recipes = {'nig':'realdata/midge.yaml','eight_schools':'realdata/schools.yaml',
               'lupus':'realdata/lupus.yaml','lin':'lin/poisson.yaml','custom_2d':'regression/portable.yaml'}
    parser.add_argument('case',choices=recipes)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    cfg=Path(__file__).resolve().parent/'easy'/recipes[args.case]
    print(epss(config=cfg,output=args.output).to_string(index=False))

if __name__=='__main__':main()
