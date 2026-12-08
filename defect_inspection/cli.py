"""Command-line entry point for evaluation and single-image inference."""
import argparse
from pathlib import Path

import torch

from .benchmark import run_benchmark
from .inference import inspect_image
from .models import Encoder


def main():
    parser = argparse.ArgumentParser(description="Evaluate MVTec AD or inspect a single image.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--categories", nargs="+", default=["bottle", "carpet"])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.image and not args.model:
        parser.error("--image requires --model")
    if not args.image and not args.data:
        parser.error("supply --data, or --image and --model")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    encoder = Encoder()
    if args.image:
        inspect_image(encoder, args.image, args.model, args.out)
    else:
        run_benchmark(encoder, args.data, args.categories, args.out)

