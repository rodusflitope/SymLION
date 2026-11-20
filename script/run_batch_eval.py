import argparse
import glob
import os
import re
import subprocess
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run evaluation (sample generation), metric computation, and Sym-CD/NSCD for experiments in batch."
    )
    parser.add_argument(
        "--exp_root",
        default="../exp",
        help="Path to exp root folder (default: ../exp)",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Specific date folder under exp_root to process (e.g. 0514, 0515)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Filter by specific dataset (e.g. airplane, chair, car)",
    )
    parser.add_argument(
        "--exp_folder",
        type=str,
        default=None,
        help="Filter by specific experiment folder name or pattern (e.g. 7b4e91h_*)",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Direct path or glob pattern to a specific checkpoint .pt file",
    )
    parser.add_argument(
        "--checkpoint_name",
        type=str,
        default="epoch_399_iters_*.pt",
        help="Pattern or filename of checkpoint to evaluate (default: epoch_399_iters_*.pt)",
    )
    parser.add_argument(
        "--batch_size_test",
        type=int,
        default=5,
        help="Batch size for metric computation (default: 5)",
    )
    parser.add_argument(
        "--device", default="cuda", help="Device for metric computation (default: cuda)"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without executing them",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Skip eval generation step if sample files already exist",
    )
    parser.add_argument(
        "--skip_symmetry",
        action="store_true",
        help="Skip Sym-CD / NSCD computation step",
    )
    parser.add_argument(
        "--sym_axis",
        type=int,
        default=0,
        help="Reflection axis for Sym-CD / NSCD (default: 0 = X)",
    )
    parser.add_argument(
        "--symmetry_output",
        type=str,
        default="results/symmetry_nscd_out.csv",
        help="Output TSV/CSV path for Sym-CD / NSCD results",
    )
    return parser.parse_args()


def extract_step_from_ckpt(ckpt_path):
    filename = os.path.basename(ckpt_path)
    match = re.search(r"iters_(\d+)", filename)
    if match:
        return match.group(1)
    match = re.search(r"epoch_(\d+)", filename)
    if match:
        return match.group(1)
    return "eval"


def extract_hash_from_folder(folder_name, dataset):
    pattern = r"^[a-z0-9]+_train_(.+)"
    match = re.match(pattern, folder_name)
    if match:
        extracted = match.group(1)
        if dataset and f"_{dataset}" in extracted:
            extracted = extracted.split(f"_{dataset}")[0]
        return extracted
    return folder_name


def find_checkpoints(
    exp_root,
    date=None,
    dataset=None,
    exp_folder=None,
    ckpt_pattern="epoch_399_iters_*.pt",
    ckpt=None,
):
    if ckpt:
        if os.path.exists(ckpt):
            return [ckpt]
        matched = glob.glob(ckpt)
        if matched:
            matched.sort()
            return matched
        print(f"Warning: Checkpoint path specified '{ckpt}' not found.")
        return []

    search_path = os.path.join(
        exp_root,
        date if date else "*",
        dataset if dataset else "*",
        exp_folder if exp_folder else "*",
        "checkpoints",
        ckpt_pattern,
    )
    matched = glob.glob(search_path)

    if not matched:
        alt_search_path = os.path.join(
            exp_root,
            date if date else "*",
            dataset if dataset else "*",
            exp_folder if exp_folder else "*",
            "checkpoints",
            "*.pt",
        )
        matched = glob.glob(alt_search_path)

    matched.sort()
    return matched


def main():
    args = parse_args()
    checkpoints = find_checkpoints(
        args.exp_root,
        args.date,
        args.dataset,
        args.exp_folder,
        args.checkpoint_name,
        args.ckpt,
    )

    if not checkpoints:
        print(f"No checkpoints found matching criteria in {args.exp_root}")
        return

    print(f"Found {len(checkpoints)} checkpoint(s) to evaluate:")
    for ckpt in checkpoints:
        print(f"  - {ckpt}")

    for idx, ckpt_path in enumerate(checkpoints, 1):
        print(f"\n=======================================================")
        print(f"  Processing [{idx}/{len(checkpoints)}]: {ckpt_path}")
        print(f"=======================================================")

        abs_ckpt = os.path.abspath(ckpt_path)
        ckpt_dir = os.path.dirname(abs_ckpt)
        exp_dir = os.path.dirname(ckpt_dir)
        dataset_dir = os.path.dirname(exp_dir)

        dataset = os.path.basename(dataset_dir)
        exp_folder = os.path.basename(exp_dir)
        step = extract_step_from_ckpt(ckpt_path)
        hash_label = extract_hash_from_folder(exp_folder, dataset)

        ref_file = f"./datasets/test_data/ref_val_{dataset}.pt"

        eval_dir = os.path.join(exp_dir, "eval")
        sample_pattern = os.path.join(eval_dir, f"samples_{step}*.pt")
        existing_samples = glob.glob(sample_pattern)

        if args.skip_eval and existing_samples:
            print(f"Found existing samples at {existing_samples[0]}, skipping eval generation.")
            sample_file = existing_samples[0]
        else:
            eval_cmd = ["bash", "./script/eval.sh", ckpt_path]
            print(f"\nStep 1: Generating samples with command:\n    {' '.join(eval_cmd)}")
            if not args.dry_run:
                res = subprocess.run(eval_cmd)
                if res.returncode != 0:
                    print(f"Error running eval.sh for {ckpt_path}, skipping metrics.")
                    continue

            samples_found = glob.glob(sample_pattern)
            if not samples_found:
                samples_found = glob.glob(os.path.join(eval_dir, "samples_*.pt"))

            if not samples_found:
                if args.dry_run:
                    sample_file = os.path.join(eval_dir, f"samples_{step}.pt")
                else:
                    print(f"Could not find generated samples in {eval_dir}")
                    continue
            else:
                sample_file = samples_found[0]

        metrics_cmd = [
            sys.executable,
            "script/compute_metrics.py",
            "--samples",
            sample_file,
            "--ref",
            ref_file,
            "--batch_size_test",
            str(args.batch_size_test),
            "--device",
            args.device,
            "--dataset",
            dataset,
            "--hash",
            hash_label,
            "--step",
            str(step),
            "--epoch",
            "eval",
        ]

        print(f"\n[>] Step 2: Computing metrics with command:\n    {' '.join(metrics_cmd)}")
        if not args.dry_run:
            res = subprocess.run(metrics_cmd)
            if res.returncode != 0:
                print(f"Error running compute_metrics.py for {sample_file}")
            else:
                print(f"Successfully completed evaluation & metrics for {exp_folder}")

        if not args.skip_symmetry:
            sym_cmd = [
                sys.executable,
                "script/compute_symmetry.py",
                "--samples",
                sample_file,
                "--ref",
                ref_file,
                "--axis",
                str(args.sym_axis),
                "--device",
                args.device,
                "--dataset",
                dataset,
                "--hash",
                hash_label,
                "--output",
                args.symmetry_output,
            ]
            print(f"\n[>] Step 3: Computing Sym-CD & NSCD with command:\n    {' '.join(sym_cmd)}")
            if not args.dry_run:
                res = subprocess.run(sym_cmd)
                if res.returncode != 0:
                    print(f"Error running compute_symmetry.py for {sample_file}")


if __name__ == "__main__":
    main()
