from __future__ import annotations

import argparse

from .paths import build_dataset_paths
from .scaffold import scaffold_source
from .sources import load_sources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="idea_data_scraper",
        description="Reusable multi-dataset idea extraction pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-sources", help="List available source adapters.")

    index_parser = subparsers.add_parser("index", help="Build the source index for a dataset.")
    index_subparsers = index_parser.add_subparsers(dest="source", required=True)
    for name, source_cls in sorted(load_sources().items()):
        source_parser = index_subparsers.add_parser(name, help=f"{name} source")
        source_cls.add_arguments(source_parser)
        source_parser.set_defaults(_source_cls=source_cls)

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Fetch full records for an indexed dataset using its saved manifest.",
    )
    fetch_parser.add_argument("--dataset", required=True)
    fetch_parser.add_argument("--budget-seconds", type=float, required=True)
    fetch_parser.add_argument(
        "--screened-only",
        action="store_true",
        help="Only fetch records that already have a screening result.",
    )
    fetch_parser.add_argument(
        "--min-fit-score",
        type=int,
        default=None,
        help="Only fetch records whose saved screening fit score meets or exceeds this value.",
    )
    fetch_parser.add_argument(
        "--selection-file",
        default=None,
        help="Optional .json or .txt file listing the only record ids that should be fetched.",
    )
    fetch_parser.add_argument(
        "--use-ideation-selection",
        action="store_true",
        help="Shortcut for using the dataset's screen_keep_ideation.json selection file.",
    )

    finalize_parser = subparsers.add_parser("finalize", help="Collapse raw JSONL into raw JSON.")
    finalize_parser.add_argument("--dataset", required=True)

    status_parser = subparsers.add_parser("status", help="Show progress for a dataset.")
    status_parser.add_argument("--dataset", required=True)

    screen_parser = subparsers.add_parser(
        "screen",
        help="Screen indexed records for niche fit before fetching or distilling.",
    )
    screen_parser.add_argument("--dataset", required=True)
    screen_parser.add_argument(
        "--niche",
        default=None,
        help="Plain-English niche definition. Saved to the manifest the first time you pass it.",
    )
    screen_parser.add_argument("--sample", type=int, default=None)
    screen_parser.add_argument("--budget-seconds", type=float, default=None)
    screen_parser.add_argument("--concurrency", type=int, default=8)

    ideation_parser = subparsers.add_parser(
        "select-ideation",
        help="Materialize an ideation keep set from screening results.",
    )
    ideation_parser.add_argument("--dataset", required=True)
    ideation_parser.add_argument(
        "--adjacent-fraction",
        type=float,
        default=0.5,
        help="How much of the fit_score=3 bucket to keep, from 0.0 to 1.0.",
    )

    distill_parser = subparsers.add_parser("distill", help="Distill raw records into idea units.")
    distill_parser.add_argument("--dataset", required=True)
    distill_parser.add_argument("--sample", type=int, default=None)
    distill_parser.add_argument("--budget-seconds", type=float, default=None)
    distill_parser.add_argument("--concurrency", type=int, default=8)
    distill_parser.add_argument(
        "--selection-file",
        default=None,
        help="Optional .json or .txt file listing the only raw record ids to distill.",
    )
    distill_parser.add_argument(
        "--use-record-cluster-selection",
        action="store_true",
        help="Shortcut for using the dataset's record_cluster_representatives.json selection file.",
    )
    distill_parser.add_argument("--dataset-description", default=None)
    distill_parser.add_argument("--voice-context", default=None)
    distill_parser.add_argument("--output-goal", default=None)
    distill_parser.add_argument("--item-label", default=None)
    distill_parser.add_argument("--supporting-label", default=None)

    embed_records_parser = subparsers.add_parser(
        "embed-records",
        help="Embed full raw records before distillation for cheaper large-scale selection.",
    )
    embed_records_parser.add_argument("--dataset", required=True)
    embed_records_parser.add_argument("--concurrency", type=int, default=16)
    embed_records_parser.add_argument("--budget-seconds", type=float, default=None)

    cluster_records_parser = subparsers.add_parser(
        "cluster-records",
        help="Cluster raw record embeddings and save one representative id per cluster.",
    )
    cluster_records_parser.add_argument("--dataset", required=True)
    cluster_records_parser.add_argument("--threshold", type=float, default=None)
    cluster_records_parser.add_argument("--target-clusters", type=int, default=None)

    embed_parser = subparsers.add_parser("embed", help="Embed insight texts for clustering.")
    embed_parser.add_argument("--dataset", required=True)
    embed_parser.add_argument("--concurrency", type=int, default=16)
    embed_parser.add_argument("--budget-seconds", type=float, default=None)

    cluster_parser = subparsers.add_parser("cluster", help="Cluster embedded insights.")
    cluster_parser.add_argument("--dataset", required=True)
    cluster_parser.add_argument("--threshold", type=float, default=0.20)

    mindmap_parser = subparsers.add_parser("mindmap", help="Project clusters into 2D node data.")
    mindmap_parser.add_argument("--dataset", required=True)

    export_parser = subparsers.add_parser(
        "export-thoughtbot",
        help="Export dataset assets for the thoughtBotWeb app.",
    )
    export_parser.add_argument("--dataset", required=True)
    export_parser.add_argument("--app-dir", required=True)
    export_parser.add_argument("--prefix", default=None)
    export_parser.add_argument("--group-count", type=int, default=None)

    scaffold_parser = subparsers.add_parser("scaffold-source", help="Create a new source adapter.")
    scaffold_parser.add_argument("name", help="Name for the new source module.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-sources":
        registry = load_sources()
        for name in sorted(registry):
            print(name)
        return

    if args.command == "scaffold-source":
        destination = scaffold_source(args.name)
        print(f"Created {destination}")
        return

    if args.command == "index":
        from .collection import run_index

        source = args._source_cls.from_namespace(args)
        paths = build_dataset_paths(source.dataset)
        run_index(source, paths)
        return

    if args.command == "fetch":
        from .collection import run_fetch

        run_fetch(
            build_dataset_paths(args.dataset),
            args.budget_seconds,
            min_fit_score=args.min_fit_score,
            screened_only=args.screened_only,
            selection_file=args.selection_file,
            use_ideation_selection=args.use_ideation_selection,
        )
        return

    if args.command == "finalize":
        from .collection import run_finalize

        run_finalize(build_dataset_paths(args.dataset))
        return

    if args.command == "status":
        from .collection import run_status

        run_status(build_dataset_paths(args.dataset))
        return

    if args.command == "screen":
        from .screening import run_screen

        run_screen(
            build_dataset_paths(args.dataset),
            niche=args.niche,
            sample=args.sample,
            budget_seconds=args.budget_seconds,
            concurrency=args.concurrency,
        )
        return

    if args.command == "select-ideation":
        from .selection import save_ideation_selection

        payload = save_ideation_selection(
            build_dataset_paths(args.dataset),
            adjacent_fraction=args.adjacent_fraction,
        )
        counts = payload.get("counts") or {}
        policy = payload.get("policy") or {}
        print(
            f"Selected {int(counts.get('selected_total', 0))} records "
            f"(strong={int(counts.get('strong_total', 0))}, "
            f"adjacent_kept={int(policy.get('adjacent_selected', 0))})"
        )
        return

    if args.command == "distill":
        from .distillation import run_distill

        run_distill(
            build_dataset_paths(args.dataset),
            sample=args.sample,
            budget_seconds=args.budget_seconds,
            concurrency=args.concurrency,
            selection_file=args.selection_file,
            use_record_cluster_selection=args.use_record_cluster_selection,
            dataset_description=args.dataset_description,
            voice_context=args.voice_context,
            output_goal=args.output_goal,
            item_label=args.item_label,
            supporting_label=args.supporting_label,
        )
        return

    if args.command == "embed-records":
        from .record_clustering import run_embed_records

        run_embed_records(
            build_dataset_paths(args.dataset),
            concurrency=args.concurrency,
            budget_seconds=args.budget_seconds,
        )
        return

    if args.command == "cluster-records":
        from .record_clustering import run_cluster_records

        run_cluster_records(
            build_dataset_paths(args.dataset),
            threshold=args.threshold,
            target_clusters=args.target_clusters,
        )
        return

    if args.command == "embed":
        from .clustering import run_embed

        run_embed(
            build_dataset_paths(args.dataset),
            concurrency=args.concurrency,
            budget_seconds=args.budget_seconds,
        )
        return

    if args.command == "cluster":
        from .clustering import run_cluster

        run_cluster(build_dataset_paths(args.dataset), threshold=args.threshold)
        return

    if args.command == "mindmap":
        from .layout import run_mindmap

        run_mindmap(build_dataset_paths(args.dataset))
        return

    if args.command == "export-thoughtbot":
        from .thoughtbot_export import run_export_thoughtbot

        run_export_thoughtbot(
            build_dataset_paths(args.dataset),
            app_dir=args.app_dir,
            prefix=args.prefix,
            group_count=args.group_count,
        )
        return

    parser.error(f"Unknown command: {args.command}")
