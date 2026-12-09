"""Prepare a separate sampled-frame cache in Colab; no training or test inputs."""
import argparse
from pathlib import Path
from cmose_frame_inputs import prepare

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--smoke',action='store_true')
    args=p.parse_args();prepare(args.output,args.smoke)
