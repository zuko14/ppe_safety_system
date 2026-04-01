"""
main.py
─────────────────────────────────────────────────────────────────────────────
PPE Safety Compliance System — Master Entry Point

Usage:
    python main.py prepare  [--dataset SHWD|demo]  [--data_dir PATH]
    python main.py train    [--epochs N] [--backbone resnet50|mobilenet_v3_large]
    python main.py evaluate [--weights weights/best.pth] [--split val|test]
    python main.py detect   [--source 0|video.mp4] [--weights weights/best.pth]

Run 'python main.py <command> --help' for per-command options.
"""

import sys
import argparse


def cmd_prepare(args):
    from data.prepare_dataset import main as _main
    sys.argv = ["prepare_dataset.py",
                "--dataset",  args.dataset,
                "--data_dir", args.data_dir,
                "--out_dir",  args.out_dir]
    _main()


def cmd_train(args):
    import sys
    from training.train import train, parse_args as _parse
    # Forward arguments by removing the 'train' subcommand
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        sys.argv.pop(1)
    train(_parse())


def cmd_evaluate(args):
    import sys
    import torch
    # Forward arguments by removing the 'evaluate' subcommand
    if len(sys.argv) > 1 and sys.argv[1] == "evaluate":
        sys.argv.pop(1)
    from config import WEIGHTS_DIR, PROCESSED_DIR
    from models.ppe_model   import build_model, load_checkpoint
    from data.ppe_dataset   import build_dataloaders
    from training.evaluate  import evaluate, per_class_report

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, test_loader = build_dataloaders(
        args.data_dir, batch_size=1
    )
    loader = val_loader if args.split == "val" else test_loader

    model = build_model()
    load_checkpoint(model, args.weights, device=device)
    model.to(device)

    mAP = evaluate(model, loader, device)
    print(f"\n[METRICS]  mAP @ IoU 0.50:0.95 = {mAP:.4f}")
    per_class_report(model, loader, device)


def cmd_detect(args):
    import sys
    from detection.realtime import run, parse_args as _parse
    # Forward arguments by removing the 'detect' subcommand
    if len(sys.argv) > 1 and sys.argv[1] == "detect":
        sys.argv.pop(1)
    run(_parse())


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PPE Safety Compliance System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── prepare ─────────────────────────────────────────────────────────────
    p_prep = sub.add_parser("prepare", help="Prepare / split the dataset")
    p_prep.add_argument("--dataset",  default="SHWD",
                        choices=["SHWD", "pictor", "custom", "demo"])
    p_prep.add_argument("--data_dir", default="data/dataset")
    p_prep.add_argument("--out_dir",  default="data/processed")
    p_prep.set_defaults(func=cmd_prepare)

    # -- train ----------------------------------------------------------------
    p_train = sub.add_parser("train", help="Train the PPE detector")
    p_train.add_argument("--epochs",      type=int,   help="Number of training epochs")
    p_train.add_argument("--batch_size",  type=int,   help="Batch size")
    p_train.add_argument("--lr",          type=float, help="Learning rate")
    p_train.add_argument("--backbone",    type=str,   choices=["resnet50", "mobilenet_v3_large"])
    p_train.add_argument("--data_dir",    type=str,   help="Path to processed data")
    p_train.set_defaults(func=cmd_train)

    # ── evaluate ─────────────────────────────────────────────────────────────
    p_eval = sub.add_parser("evaluate", help="Evaluate model on val/test set")
    p_eval.add_argument("--weights",  default="weights/best.pth")
    p_eval.add_argument("--split",    default="val", choices=["val", "test"])
    p_eval.add_argument("--data_dir", default="data/processed")
    p_eval.set_defaults(func=cmd_evaluate)

    # -- detect ---------------------------------------------------------------
    p_det = sub.add_parser("detect", help="Run real-time webcam/video detection")
    p_det.add_argument("--source",  help="Video source: 0 (webcam) or path to video file")
    p_det.add_argument("--weights", help="Path to model weights (.pth)")
    p_det.add_argument("--conf",    type=float, help="Confidence threshold")
    p_det.add_argument("--device",  choices=["auto", "cuda", "cpu"])
    p_det.set_defaults(func=cmd_detect)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
