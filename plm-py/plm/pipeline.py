"""
Module: pipeline
Description: Command-line dispatch for precompute and viewer modes.
"""
from __future__ import annotations
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        prog="plm",
        description="Propagation Loss Model — Elephant Island ice event acoustics")

    parser.add_argument(
        "--precompute", action="store_true",
        help="Run GPU precompute phase (requires CUDA)")
    parser.add_argument(
        "--gebco", type=str, default=None,
        help="Path to GEBCO NetCDF file")
    parser.add_argument(
        "--gebco-global", type=str, default=None,
        help="Path to global GEBCO NetCDF file for Phase 4 extrapolation")
    parser.add_argument(
        "--glorys", type=str, default=None,
        help="Path to GLORYS12V1 NetCDF file")
    parser.add_argument(
        "--era5", type=str, default=None,
        help="Path to ERA5 NetCDF file")
    parser.add_argument(
        "--dutkiewicz", type=str, default=None,
        help="Path to Dutkiewicz sediment data")
    parser.add_argument(
        "--nsidc", type=str, default=None,
        help="Path to NSIDC sea ice directory")
    parser.add_argument(
        "--months", type=str, default=None,
        help="Comma-separated months to precompute (default: all)")

    args = parser.parse_args()

    if args.precompute:
        _run_precompute(args)
    else:
        _run_viewer(args)


def _run_precompute(args):
    from .precompute import run

    months = None
    if args.months:
        months = [int(m.strip()) for m in args.months.split(",")]

    run(gebco_path=args.gebco,
        glorys_path=args.glorys,
        era5_path=args.era5,
        dutkiewicz_path=args.dutkiewicz,
        gebco_global_path=args.gebco_global,
        nsidc_path=args.nsidc,
        months=months)


def _run_viewer(args):
    from .viewer import launch
    launch(gebco_path=args.gebco)


if __name__ == "__main__":
    main()
