"""
CRC Lipid Biomarker ML Pipeline — Main Entry Point

Reproduces and extends the machine learning analysis from:

  Krishnan, S.T. et al. (2023). Staging of colorectal cancer using lipid
  biomarkers and machine learning. Metabolomics, 19(10), 84.
  https://doi.org/10.1007/s11306-023-02049-z

Dataset: MetaboLights MTBLS5364
  https://www.ebi.ac.uk/metabolights/MTBLS5364

Usage
-----
  # Using real data (download from MetaboLights first):
  python main.py --data data/MTBLS5364.csv

  # Using synthetic demo data:
  python main.py --synthetic

  # Full pipeline with clinical features:
  python main.py --synthetic --include-clinical --output-dir results/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Local imports
sys.path.insert(0, str(Path(__file__).parent))
from src.data.loader import CRCDataLoader
from src.features.selector import SparseFeatureSelector
from src.models.classifier import CRCClassifier
from src.models.survival import run_kaplan_meier
from src.visualization.plots import (
    plot_pca, plot_feature_importance,
    plot_confusion_matrix, plot_roc_curves
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CRC Lipid Biomarker ML Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to CSV data file downloaded from MetaboLights MTBLS5364"
    )
    parser.add_argument(
        "--synthetic", action="store_true",
        help="Generate synthetic demo data (use when real data unavailable)"
    )
    parser.add_argument(
        "--groups", nargs="+", default=None,
        help="Subset of groups to include, e.g. --groups CFI CRC CLM"
    )
    parser.add_argument(
        "--include-clinical", action="store_true",
        help="Include chemokine and gene mutation features (multi-omics model)"
    )
    parser.add_argument(
        "--n-features", type=int, default=16,
        help="Number of features to select (default 16, as in paper)"
    )
    parser.add_argument(
        "--selection-method", type=str, default="consensus",
        choices=["lasso", "elasticnet", "anova", "rf", "consensus"],
        help="Feature selection method (default: consensus)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="results/",
        help="Directory for output figures and model files"
    )
    parser.add_argument(
        "--no-survival", action="store_true",
        help="Skip survival analysis"
    )
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  CRC LIPID BIOMARKER ML PIPELINE")
    print("  Krishnan et al. (2023) Metabolomics 19(10):84")
    print("=" * 65)

    # ── 1. LOAD DATA ────────────────────────────────────────────────
    print("\n[1/5] Loading data...")
    loader = CRCDataLoader(scale=False)  # Scaler applied per-CV fold in classifier

    if args.synthetic:
        df = loader.load_synthetic(random_state=42)
        print("  ⚠  Using SYNTHETIC data. Download real data from:")
        print("     https://www.ebi.ac.uk/metabolights/MTBLS5364")
    elif args.data:
        df = loader.load_from_csv(args.data)
    else:
        print("ERROR: Provide --data <path> or use --synthetic")
        sys.exit(1)

    # ── 2. FEATURE SELECTION ────────────────────────────────────────
    print(f"\n[2/5] Sparse feature selection "
          f"(method={args.selection_method}, n={args.n_features})...")

    X_full, y, feature_names = loader.get_feature_matrix(
        df, groups=args.groups,
        include_clinical=args.include_clinical
    )
    class_names = ["CFI", "CRC", "CLM"][:len(np.unique(y))]

    # PCA on full feature set (before selection)
    print("  Generating PCA plot (all features)...")
    plot_pca(X_full, y, feature_names=feature_names,
             class_names=class_names,
             title="PCA — All Lipid Features",
             output_path=str(out_dir / "pca_all_features.png"))

    selector = SparseFeatureSelector(
        method=args.selection_method,
        n_features=args.n_features,
        random_state=42
    )
    X_selected, selected_features = selector.fit_transform(
        X_full, y, feature_names
    )

    # Save feature ranking
    ranking = selector.get_ranking_table()
    ranking.to_csv(out_dir / "feature_ranking.csv", index=False)
    print(f"  Feature ranking saved → {out_dir}/feature_ranking.csv")
    print(f"  Top 5 selected features: {selected_features[:5]}")

    # PCA on selected features
    print("  Generating PCA plot (selected features)...")
    plot_pca(X_selected, y, feature_names=selected_features,
             class_names=class_names,
             title=f"PCA — Top {args.n_features} Selected Features",
             output_path=str(out_dir / "pca_selected_features.png"))

    # ── 3. CLASSIFICATION ───────────────────────────────────────────
    print(f"\n[3/5] Training classifiers on {X_selected.shape[1]} features...")
    clf = CRCClassifier(test_size=0.25, cv_folds=5, random_state=42)
    results = clf.fit_evaluate(X_selected, y, feature_names=selected_features)

    clf.print_leaderboard()

    # Save model
    model_path = str(out_dir / "best_model.pkl")
    clf.save(model_path)

    # Feature importance from best model
    try:
        fi_df = clf.get_feature_importance_df()
        fi_df.to_csv(out_dir / "feature_importances.csv", index=False)
        plot_feature_importance(
            fi_df, top_n=min(args.n_features, len(fi_df)),
            title=f"Top Biomarkers — {clf.best_model_name_}",
            output_path=str(out_dir / "feature_importance.png")
        )
    except ValueError:
        print("  Feature importances not available for best model.")

    # Confusion matrix + ROC for best model
    y_pred = clf.predict(clf._X_test)
    plot_confusion_matrix(
        clf._y_test, y_pred,
        class_names=class_names,
        title=f"Confusion Matrix — {clf.best_model_name_}",
        output_path=str(out_dir / "confusion_matrix.png")
    )

    best_pipeline = clf.best_model_
    if hasattr(best_pipeline.named_steps["clf"], "predict_proba"):
        y_proba = best_pipeline.predict_proba(clf._X_test)
        auc_scores = plot_roc_curves(
            clf._y_test, y_proba,
            class_names=class_names,
            title=f"ROC Curves — {clf.best_model_name_}",
            output_path=str(out_dir / "roc_curves.png")
        )
        print(f"\n  ROC-AUC scores: "
              + ", ".join(f"{k}={v:.3f}" for k, v in auc_scores.items()))

    # ── 4. SURVIVAL ANALYSIS ────────────────────────────────────────
    if not args.no_survival:
        print("\n[4/5] Kaplan-Meier survival analysis...")
        try:
            durations, events, group_labels = loader.get_survival_data(
                df, groups=args.groups
            )
            km_result = run_kaplan_meier(
                durations, events, group_labels,
                title="Disease-Free Survival by Group",
                output_path=str(out_dir / "kaplan_meier_dfs.png")
            )
            print(f"  Log-rank p = {km_result['log_rank_p']:.4f}")
            for grp, stats in km_result["group_stats"].items():
                print(f"  {grp}: median DFS = {stats['median_survival']:.2f} yr "
                      f"(n={stats['n_subjects']})")
        except Exception as e:
            print(f"  Survival analysis skipped: {e}")
    else:
        print("\n[4/5] Survival analysis skipped (--no-survival).")

    # ── 5. SUMMARY ──────────────────────────────────────────────────
    print(f"\n[5/5] Pipeline complete in {time.time()-t0:.1f}s")
    print(f"  All outputs saved to: {out_dir.resolve()}")
    print("\n  Files generated:")
    for f in sorted(out_dir.iterdir()):
        print(f"    {f.name}")
    print("\n  To reproduce with real data, download MTBLS5364 from:")
    print("  https://www.ebi.ac.uk/metabolights/MTBLS5364")


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)
