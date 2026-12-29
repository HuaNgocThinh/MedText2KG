"""Prepare/verify R6-05B v6 and handle single-annotator v2 payloads offline."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.datasets import r6_05_pilot  # noqa: E402
from medtext2kg.datasets import r6_05_single_annotator as v5  # noqa: E402
from medtext2kg.datasets import r6_05_single_annotator_v6 as v6  # noqa: E402
from medtext2kg.datasets import r6_05_single_annotator_v7 as v7  # noqa: E402

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _external_file(
    path: Path,
    *,
    must_exist: bool,
    artifact_root: Path | None = None,
    protected_artifact_roots: tuple[Path, ...] = (),
) -> Path:
    if not path.is_absolute():
        raise v6.R605SingleAnnotatorV6Error("raw payload paths must be absolute and outside Git")
    for component in reversed((path, *path.parents)):
        if component.is_symlink():
            raise v6.R605SingleAnnotatorV6Error(f"refusing symlink path: {component}")
    resolved = path.resolve(strict=False)
    repository = REPOSITORY_ROOT.resolve()
    if resolved == repository or repository in resolved.parents:
        raise v6.R605SingleAnnotatorV6Error("raw submissions and payloads must stay outside Git")
    protected_roots = (
        *((artifact_root or v6.R605_V6_OUTPUT_ROOT),),
        *protected_artifact_roots,
    )
    for protected_root in protected_roots:
        resolved_artifact_root = protected_root.resolve(strict=False)
        if resolved == resolved_artifact_root or resolved_artifact_root in resolved.parents:
            raise v6.R605SingleAnnotatorV6Error(
                "raw submissions must stay outside immutable artifacts"
            )
    if must_exist and (not path.is_file() or not os.access(path, os.R_OK)):
        raise v6.R605SingleAnnotatorV6Error(f"external input file is unavailable: {path}")
    if not must_exist and (
        path.exists() or not path.parent.is_dir() or not os.access(path.parent, os.W_OK)
    ):
        raise v6.R605SingleAnnotatorV6Error(
            f"external output path unavailable or already exists: {path}"
        )
    return path


def _write_exclusive(path: Path, payload: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    except BaseException as exc:
        try:
            path.unlink()
        except OSError as cleanup_error:
            exc.add_note(f"could not remove this run's partial output file: {cleanup_error}")
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare-artifact", help="publish immutable artifact v6")
    prepare.add_argument("--output-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    prepare.add_argument("--parent-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    prepare.add_argument("--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT)

    verify = commands.add_parser("verify-artifact", help="verify artifact v6")
    verify.add_argument("--artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    verify.add_argument("--parent-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    verify.add_argument("--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT)

    status = commands.add_parser("status", help="show v6 prepared-package counters")
    status.add_argument("--artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    status.add_argument("--parent-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    status.add_argument("--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT)

    validate = commands.add_parser("validate", help="validate one external v2 submission")
    validate.add_argument("--submission", type=Path, required=True)
    validate.add_argument("--artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    validate.add_argument("--parent-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    validate.add_argument("--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT)

    validate_v7 = commands.add_parser(
        "validate-v7", help="validate one external v2 submission against artifact v7"
    )
    validate_v7.add_argument("--submission", type=Path, required=True)
    validate_v7.add_argument("--artifact-root", type=Path, default=v7.R605_V7_OUTPUT_ROOT)
    validate_v7.add_argument("--v6-artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    validate_v7.add_argument("--v5-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    validate_v7.add_argument(
        "--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    render = commands.add_parser(
        "render-request", help="write the approved AI prompt for one document"
    )
    render.add_argument("--document-id", required=True)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    render.add_argument("--parent-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    render.add_argument("--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT)

    bundle = commands.add_parser(
        "build-ai-provenance", help="compute checksums and bundle external raw AI bytes"
    )
    bundle.add_argument(
        "--artifact-root",
        "--v6-artifact-root",
        dest="artifact_root",
        type=Path,
        default=v6.R605_V6_OUTPUT_ROOT,
    )
    bundle.add_argument("--v7-artifact-root", type=Path, default=v7.R605_V7_OUTPUT_ROOT)
    bundle.add_argument("--v5-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    bundle.add_argument("--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT)
    bundle.add_argument("--request", type=Path, required=True)
    bundle.add_argument("--response", type=Path, required=True)
    bundle.add_argument("--decisions", type=Path, required=True)
    bundle.add_argument("--output", type=Path, required=True)
    bundle.add_argument("--tool", required=True, help="use literal unknown when unavailable")
    bundle.add_argument("--model", required=True, help="use literal unknown when unavailable")
    bundle.add_argument("--version", required=True, help="use literal unknown when unavailable")
    bundle.add_argument("--generated-at", required=True, help="ISO-8601 timestamp")
    bundle.add_argument("--prompt-template-sha256", required=True)

    prepare_v7 = commands.add_parser(
        "prepare-v7", help="publish immutable synthetic pilot artifact v7"
    )
    prepare_v7.add_argument("--output-root", type=Path, default=v7.R605_V7_OUTPUT_ROOT)
    prepare_v7.add_argument("--v6-artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    prepare_v7.add_argument("--v5-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    prepare_v7.add_argument(
        "--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    verify_v7 = commands.add_parser("verify-v7", help="verify artifact v7 and its v6 parent")
    verify_v7.add_argument("--artifact-root", type=Path, default=v7.R605_V7_OUTPUT_ROOT)
    verify_v7.add_argument("--v6-artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    verify_v7.add_argument("--v5-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    verify_v7.add_argument(
        "--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    status_v7 = commands.add_parser("status-v7", help="show v7 pilot permission and counters")
    status_v7.add_argument("--artifact-root", type=Path, default=v7.R605_V7_OUTPUT_ROOT)
    status_v7.add_argument("--v6-artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    status_v7.add_argument("--v5-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    status_v7.add_argument(
        "--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    render_v7 = commands.add_parser(
        "render-request-v7", help="write one approved v7 AI proposal request; no provider call"
    )
    render_v7.add_argument("--document-id", required=True)
    render_v7.add_argument("--output", type=Path, required=True)
    render_v7.add_argument("--artifact-root", type=Path, default=v7.R605_V7_OUTPUT_ROOT)
    render_v7.add_argument("--v6-artifact-root", type=Path, default=v6.R605_V6_OUTPUT_ROOT)
    render_v7.add_argument("--v5-artifact-root", type=Path, default=v5.R605_V5_OUTPUT_ROOT)
    render_v7.add_argument(
        "--v4-artifact-root", type=Path, default=r6_05_pilot.R605_V4_OUTPUT_ROOT
    )

    commands.add_parser("schema", help="print the v2 submission schema")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "schema":
            print(
                json.dumps(
                    v6.R605SingleAnnotatorSubmissionV2.model_json_schema(),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "prepare-artifact":
            result = v6.prepare_r605_single_annotator_artifacts_v6(
                output_root=args.output_root,
                parent_artifact_root=args.parent_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "verify-artifact":
            result = v6.verify_r605_single_annotator_artifacts_v6(
                args.artifact_root,
                parent_artifact_root=args.parent_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "status":
            result = v6.read_r605_single_annotator_status_v6(
                args.artifact_root,
                parent_artifact_root=args.parent_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "validate":
            submission_path = _external_file(
                args.submission,
                must_exist=True,
                artifact_root=args.artifact_root,
            )
            context = v6.load_r605_single_artifact_context_v6(
                args.artifact_root,
                parent_artifact_root=args.parent_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
            result = v6.validate_single_annotator_submission_v2_bytes(
                submission_path.read_bytes(), context
            )
            print(result.model_dump_json(indent=2))
            return 0 if result.valid else 2
        elif args.command == "validate-v7":
            submission_path = _external_file(
                args.submission,
                must_exist=True,
                artifact_root=args.artifact_root,
                protected_artifact_roots=(
                    args.v6_artifact_root,
                    args.v5_artifact_root,
                    args.v4_artifact_root,
                ),
            )
            context = v7.load_r605_single_artifact_context_v7(
                args.artifact_root,
                v6_artifact_root=args.v6_artifact_root,
                v5_artifact_root=args.v5_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
            result = v7.validate_single_annotator_submission_v2_bytes_v7(
                submission_path.read_bytes(), context
            )
            print(result.model_dump_json(indent=2))
            return 0 if result.valid else 2
        elif args.command == "render-request":
            output_path = _external_file(
                args.output,
                must_exist=False,
                artifact_root=args.artifact_root,
            )
            context = v6.load_r605_single_artifact_context_v6(
                args.artifact_root,
                parent_artifact_root=args.parent_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
            raw_request = v6.render_r605_ai_request_bytes_v2(context, args.document_id)
            _write_exclusive(output_path, raw_request)
            print(
                json.dumps(
                    {
                        "written": True,
                        "path": str(output_path),
                        "document_id": args.document_id,
                        "request_sha256": v6.sha256_bytes(raw_request),
                        "byte_count": len(raw_request),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        elif args.command == "prepare-v7":
            result = v7.prepare_r605_single_annotator_artifacts_v7(
                output_root=args.output_root,
                v6_artifact_root=args.v6_artifact_root,
                v5_artifact_root=args.v5_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "verify-v7":
            result = v7.verify_r605_single_annotator_artifacts_v7(
                args.artifact_root,
                v6_artifact_root=args.v6_artifact_root,
                v5_artifact_root=args.v5_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "status-v7":
            result = v7.read_r605_single_annotator_status_v7(
                args.artifact_root,
                v6_artifact_root=args.v6_artifact_root,
                v5_artifact_root=args.v5_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
        elif args.command == "render-request-v7":
            output_path = _external_file(
                args.output,
                must_exist=False,
                artifact_root=args.artifact_root,
                protected_artifact_roots=(
                    args.v6_artifact_root,
                    args.v5_artifact_root,
                    args.v4_artifact_root,
                ),
            )
            context = v7.load_r605_single_artifact_context_v7(
                args.artifact_root,
                v6_artifact_root=args.v6_artifact_root,
                v5_artifact_root=args.v5_artifact_root,
                v4_artifact_root=args.v4_artifact_root,
                repository_root=REPOSITORY_ROOT,
            )
            raw_request = v7.render_r605_ai_request_bytes_v3(context, args.document_id)
            _write_exclusive(output_path, raw_request)
            print(
                json.dumps(
                    {
                        "written": True,
                        "path": str(output_path),
                        "document_id": args.document_id,
                        "request_sha256": v6.sha256_bytes(raw_request),
                        "byte_count": len(raw_request),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        elif args.command == "build-ai-provenance":
            request_path = _external_file(
                args.request,
                must_exist=True,
                artifact_root=args.artifact_root,
                protected_artifact_roots=(
                    args.v7_artifact_root,
                    args.v5_artifact_root,
                    args.v4_artifact_root,
                ),
            )
            response_path = _external_file(
                args.response,
                must_exist=True,
                artifact_root=args.artifact_root,
                protected_artifact_roots=(
                    args.v7_artifact_root,
                    args.v5_artifact_root,
                    args.v4_artifact_root,
                ),
            )
            decisions_path = _external_file(
                args.decisions,
                must_exist=True,
                artifact_root=args.artifact_root,
                protected_artifact_roots=(
                    args.v7_artifact_root,
                    args.v5_artifact_root,
                    args.v4_artifact_root,
                ),
            )
            output_path = _external_file(
                args.output,
                must_exist=False,
                artifact_root=args.artifact_root,
                protected_artifact_roots=(
                    args.v7_artifact_root,
                    args.v5_artifact_root,
                    args.v4_artifact_root,
                ),
            )
            decisions_payload = json.loads(
                decisions_path.read_text(encoding="utf-8"),
                object_pairs_hook=v6._unique_json_object,  # noqa: SLF001
            )
            if not isinstance(decisions_payload, dict) or set(decisions_payload) != {"decisions"}:
                raise v6.R605SingleAnnotatorV6Error(
                    "decisions file must be an object containing only decisions"
                )
            if not isinstance(decisions_payload["decisions"], list):
                raise v6.R605SingleAnnotatorV6Error("decisions must be a JSON list")
            provenance = v6.build_ai_assistance_provenance_v2(
                request_bytes=request_path.read_bytes(),
                response_bytes=response_path.read_bytes(),
                decisions=decisions_payload["decisions"],
                tool=args.tool,
                model=args.model,
                version=args.version,
                generated_at=args.generated_at,
                prompt_template_sha256=args.prompt_template_sha256,
            )
            _write_exclusive(
                output_path,
                (
                    json.dumps(provenance, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
                ).encode("utf-8"),
            )
            print(
                json.dumps(
                    {
                        "written": True,
                        "path": str(output_path),
                        "request_sha256": provenance["request_sha256"],
                        "response_sha256": provenance["response_sha256"],
                        "proposal_count": len(provenance["proposals"]),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
    except (OSError, ValueError, v6.R605SingleAnnotatorV6Error, json.JSONDecodeError) as exc:
        print(f"R6-05 single-annotator CLI failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
