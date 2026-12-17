from __future__ import annotations

import argparse
import os
import sys
import csv

import numpy as np
import torch

sys.path.append('.')


def chamfer_distance_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    dists_xy = torch.cdist(x, y, p=2.0).pow(2).clamp(min=0.0)  # [B, N, M]
    min_xy = dists_xy.min(dim=2)[0].mean(dim=1)  # [B]
    min_yx = dists_xy.min(dim=1)[0].mean(dim=1)  # [B]
    return min_xy + min_yx


def compute_aabb_diagonal_sq(pc: torch.Tensor) -> torch.Tensor:
    """Squared AABB diagonal length per point cloud: ||max(P) - min(P)||_2^2."""
    mins = pc.amin(dim=1)  # [B, 3]
    maxs = pc.amax(dim=1)  # [B, 3]
    return (maxs - mins).pow(2).sum(dim=-1).clamp(min=1e-12)


def reflection_symmetry_metrics(
    pc: torch.Tensor,
    axis: int = 0,
    batch_size: int = 64,
    center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-shape Sym-CD and NSCD (Caytuiro & Sipiran, C&G 2026, Eq. 1-2):
        Sym-CD(P) = CD(P, R_axis(P))
        NSCD(P)   = CD(P, R_axis(P)) / diag(AABB(P))^2
    """
    B = pc.shape[0]
    pc_eval = pc - pc.mean(dim=1, keepdim=True) if center else pc

    pc_r = pc_eval.clone()
    pc_r[:, :, axis] = -pc_r[:, :, axis]

    all_cd = []
    for i in range(0, B, batch_size):
        j = min(i + batch_size, B)
        cd = chamfer_distance_batch(pc_eval[i:j], pc_r[i:j])
        all_cd.append(cd)
    sym_cd = torch.cat(all_cd, dim=0)
    diag_sq = compute_aabb_diagonal_sq(pc_eval)
    nscd = sym_cd / diag_sq
    return sym_cd, nscd


def load_and_denormalize(samples_path: str, ref_path: str):
    ref_data = torch.load(ref_path, map_location='cpu')
    ref_pcs = ref_data['ref'][:, :, :3]
    m_pcs = ref_data['mean']
    s_pcs = ref_data['std']

    gen_pcs = torch.load(samples_path, map_location='cpu')
    if isinstance(gen_pcs, dict):
        gen_pcs = gen_pcs['ref']

    if gen_pcs.shape[1] > ref_pcs.shape[1]:
        xperm = np.random.permutation(np.arange(gen_pcs.shape[1]))[
            :ref_pcs.shape[1]]
        gen_pcs = gen_pcs[:, xperm]

    N_ref = ref_pcs.shape[0]
    m_pcs = m_pcs[:N_ref]
    s_pcs = s_pcs[:N_ref]
    ref_pcs = ref_pcs[:N_ref]
    gen_pcs = gen_pcs[:N_ref]

    if gen_pcs.shape[2] == 6:
        gen_pcs = gen_pcs[:, :, :3]
    if ref_pcs.shape[2] == 6:
        ref_pcs = ref_pcs[:, :, :3]

    ref_pcs = ref_pcs * s_pcs + m_pcs
    gen_pcs = gen_pcs * s_pcs + m_pcs

    return gen_pcs, ref_pcs


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compute Reflection Symmetry CD and NSCD on LION samples')
    parser.add_argument('--samples', required=True,
                        help='Path to generated samples .pt file')
    parser.add_argument('--ref', required=True,
                        help='Path to reference ref_val_*.pt file')
    parser.add_argument('--axis', type=int, default=0,
                        help='Reflection axis: 0=X, 1=Y, 2=Z (default: 0)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Sub-batch size for CD computation')
    parser.add_argument('--device', default='cuda',
                        help='Device (cuda, cpu)')
    parser.add_argument('--no_center', action='store_true',
                        help='Do not subtract per-shape centroid before reflecting across axis=0')
    parser.add_argument('--dataset', default='',
                        help='Dataset label for CSV output')
    parser.add_argument('--hash', default='',
                        help='Run hash/name for CSV output')
    parser.add_argument('--output', default='results/symmetry_nscd_out.csv',
                        help='Path to output CSV file')
    return parser.parse_args()


def main():
    args = parse_args()
    axis_names = {0: 'X', 1: 'Y', 2: 'Z'}
    axis_name = axis_names.get(args.axis, str(args.axis))
    center = not args.no_center

    print(f'[Symmetry] Loading samples: {args.samples}')
    print(f'[Symmetry] Loading reference: {args.ref}')
    print(f'[Symmetry] Reflection axis: {axis_name} (index {args.axis}), center={center}')

    gen_pcs, ref_pcs = load_and_denormalize(args.samples, args.ref)
    print(f'[Symmetry] gen shape: {gen_pcs.shape}, ref shape: {ref_pcs.shape}')

    device = torch.device(args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    gen_pcs = gen_pcs.to(device).float()
    ref_pcs = ref_pcs.to(device).float()

    print('[Symmetry] Computing Sym-CD & NSCD for generated samples...')
    with torch.no_grad():
        sym_cd_gen, nscd_gen = reflection_symmetry_metrics(
            gen_pcs, axis=args.axis, batch_size=args.batch_size, center=center)

    print('[Symmetry] Computing Sym-CD & NSCD for reference (GT)...')
    with torch.no_grad():
        sym_cd_ref, nscd_ref = reflection_symmetry_metrics(
            ref_pcs, axis=args.axis, batch_size=args.batch_size, center=center)

    mean_gen = sym_cd_gen.mean().item()
    std_gen = sym_cd_gen.std().item()
    mean_ref = sym_cd_ref.mean().item()
    std_ref = sym_cd_ref.std().item()
    ratio = mean_gen / max(mean_ref, 1e-12)

    nscd_mean_gen = nscd_gen.mean().item()
    nscd_std_gen = nscd_gen.std().item()
    nscd_mean_ref = nscd_ref.mean().item()
    nscd_std_ref = nscd_ref.std().item()
    nscd_ratio = nscd_mean_gen / max(nscd_mean_ref, 1e-12)

    print('\n' + '=' * 66)
    print(f'  Reflection Symmetry Metrics (axis={axis_name}, center={center})')
    print('=' * 66)
    print(f'  Sym-CD Gen: mean={mean_gen:.6f}  std={std_gen:.6f}')
    print(f'  Sym-CD Ref: mean={mean_ref:.6f}  std={std_ref:.6f}  | Ratio={ratio:.4f}')
    print(f'  NSCD   Gen: mean={nscd_mean_gen:.6f}  std={nscd_std_gen:.6f}')
    print(f'  NSCD   Ref: mean={nscd_mean_ref:.6f}  std={nscd_std_ref:.6f}  | Ratio={nscd_ratio:.4f}')
    print('=' * 66)

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    file_exists = os.path.exists(args.output)
    with open(args.output, 'a', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        if not file_exists:
            writer.writerow([
                'Dataset', 'Model', 'Axis', 'Centered',
                'Sym-CD Gen (mean)', 'Sym-CD Gen (std)',
                'Sym-CD Ref (mean)', 'Sym-CD Ref (std)',
                'Sym-CD Ratio',
                'NSCD Gen (mean)', 'NSCD Gen (std)',
                'NSCD Ref (mean)', 'NSCD Ref (std)',
                'NSCD Ratio',
            ])
        writer.writerow([
            args.dataset or 'unknown',
            args.hash or 'unknown',
            axis_name,
            str(center),
            f'{mean_gen:.6f}',
            f'{std_gen:.6f}',
            f'{mean_ref:.6f}',
            f'{std_ref:.6f}',
            f'{ratio:.4f}',
            f'{nscd_mean_gen:.6f}',
            f'{nscd_std_gen:.6f}',
            f'{nscd_mean_ref:.6f}',
            f'{nscd_std_ref:.6f}',
            f'{nscd_ratio:.4f}',
        ])
    print(f'[Symmetry] Results appended to {args.output}')


if __name__ == '__main__':
    main()
