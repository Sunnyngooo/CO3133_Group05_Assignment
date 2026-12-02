"""Shared training arguments without importing PyTorch in the supervisor."""

import argparse
import re


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/assignment3-training.yaml")
    parser.add_argument("--model",choices=("image_only","text_only","concat","cross_attention"),required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--epochs",type=int)
    parser.add_argument("--resume-run",help="Warm-start a separate run from a prior best checkpoint")
    parser.add_argument("--smoke",action="store_true",help="One batch forward/backward only; no experiment result")
    args=parser.parse_args(argv)
    if args.resume_run and args.smoke:
        parser.error("resume-run cannot be combined with smoke")
    if args.run_name and not re.fullmatch(r"[A-Za-z0-9_-]+",args.run_name):
        parser.error("run-name must contain only letters, digits, underscores or hyphens")
    return args
