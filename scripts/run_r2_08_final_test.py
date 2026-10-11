"""Run and analyze the explicitly unsealed frozen R2-08 A/B/C final test."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.evaluation.final_test import (  # noqa: E402
    DEFAULT_FINAL_TEST_INPUT,
    DEFAULT_FINAL_TEST_OUTPUT_DIR,
    FinalInputContract,
    FinalModelLabel,
    FinalTestRuntimeContract,
    analyze_final_test,
    final_test_artifact_paths,
    load_final_test_context,
    run_final_test_model,
    verify_final_model_contract,
    verify_frozen_adapter_identity,
    write_final_test_integrity_manifest,
)
from medtext2kg.evaluation.protocol import (  # noqa: E402
    DEFAULT_FINAL_EVALUATION_PROTOCOL,
)
from medtext2kg.retrieval.config import load_ontology_retrieval_config  # noqa: E402
from medtext2kg.retrieval.retriever import OntologyRetriever  # noqa: E402
from medtext2kg.student.inference import (  # noqa: E402
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    DEFAULT_STUDENT_MODEL,
    StudentInferenceEngine,
    set_inference_seed,
)
from medtext2kg.student.kd_inference import (  # noqa: E402
    StudentKDInferenceEngine,
    build_frozen_ontology_index_reference,
)
from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION  # noqa: E402
from medtext2kg.student.kd_text_only_inference import (  # noqa: E402
    StudentKDTextOnlyInferenceEngine,
)
from medtext2kg.student.kd_text_only_prompts import (  # noqa: E402
    STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
)
from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION  # noqa: E402

DEFAULT_RETRIEVAL_CONFIG = Path("configs/ontology_retrieval.yaml")
DEFAULT_ONTOLOGY_INDEX = Path("data/processed/ontology_index")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run one frozen model on explicitly unsealed test")
    _add_test_access_arguments(run)
    run.add_argument("--model-label", choices=("A", "B", "C"), required=True)
    run.add_argument("--adapter", type=Path, required=True)
    run.add_argument("--model", default=DEFAULT_STUDENT_MODEL)
    run.add_argument("--revision")
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    run.add_argument("--retrieval-config", type=Path, default=DEFAULT_RETRIEVAL_CONFIG)
    run.add_argument("--ontology-index", type=Path, default=DEFAULT_ONTOLOGY_INDEX)
    run.add_argument(
        "--resume",
        action="store_true",
        help="Skip every atomically checkpointed terminal prediction for this model",
    )

    analyze = subparsers.add_parser(
        "analyze",
        help="Evaluate aligned A/B/C predictions and write final_comparison.json",
    )
    _add_test_access_arguments(analyze)
    analyze.add_argument("--summary-output", type=Path)

    integrity = subparsers.add_parser(
        "integrity",
        help="Hash final artifacts without reading the test dataset",
    )
    integrity.add_argument("--output-dir", type=Path, default=DEFAULT_FINAL_TEST_OUTPUT_DIR)
    integrity.add_argument("--integrity-output", type=Path)
    return parser


def _add_test_access_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicit one-time authorization required before the sealed test path is touched",
    )
    parser.add_argument("--protocol-id", required=True)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_FINAL_EVALUATION_PROTOCOL,
    )
    parser.add_argument("--test-input", type=Path, default=DEFAULT_FINAL_TEST_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FINAL_TEST_OUTPUT_DIR)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "integrity":
            payload = write_final_test_integrity_manifest(
                args.output_dir,
                output_path=args.integrity_output,
            )
        else:
            context = load_final_test_context(
                args.test_input,
                allow_test=args.allow_test,
                protocol_id=args.protocol_id,
                protocol_path=args.protocol,
            )
            if args.command == "run":
                payload = _run_one_model(args, context)
            else:
                summary = analyze_final_test(
                    context,
                    output_dir=args.output_dir,
                    summary_path=args.summary_output,
                )
                payload = summary.model_dump(mode="json", exclude_none=False)
    except (ImportError, OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"R2-08 final test failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _run_one_model(args: argparse.Namespace, context) -> dict[str, object]:
    label: FinalModelLabel = args.model_label
    model_definition = next(model for model in context.protocol.models if model.label == label)
    runtime_contract = _runtime_contract(label, args.model, args.max_new_tokens)
    has_retrieval = label == "C"
    verify_final_model_contract(
        model_definition,
        runtime_contract,
        has_retrieval=has_retrieval,
    )
    verify_frozen_adapter_identity(model_definition, args.adapter)
    set_inference_seed(args.seed)
    ontology_index = None
    if label == "A":
        engine = StudentInferenceEngine.load(
            args.model,
            revision=args.revision,
            adapter_path=args.adapter,
            max_new_tokens=args.max_new_tokens,
        )
    elif label == "B":
        engine = StudentKDTextOnlyInferenceEngine.load(
            adapter_path=args.adapter,
            model_name=args.model,
            revision=args.revision,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        retrieval_config = load_ontology_retrieval_config(args.retrieval_config)
        retriever = OntologyRetriever.load(args.ontology_index)
        if retriever.config != retrieval_config:
            raise ValueError("Ontology index config does not match --retrieval-config")
        ontology_index = build_frozen_ontology_index_reference(
            args.ontology_index,
            retriever=retriever,
        )
        engine = StudentKDInferenceEngine.load(
            retriever=retriever,
            adapter_path=args.adapter,
            model_name=args.model,
            revision=args.revision,
            max_new_tokens=args.max_new_tokens,
        )

    output, manifest_output, metrics_output = final_test_artifact_paths(
        args.output_dir,
        label,
    )
    predictions, manifest, metrics = run_final_test_model(
        context,
        model_label=label,
        engine=engine,
        runtime_contract=runtime_contract,
        adapter_path=args.adapter,
        output_path=output,
        manifest_path=manifest_output,
        metrics_path=metrics_output,
        requested_model_revision=args.revision,
        ontology_index=ontology_index,
        seed=args.seed,
        resume=args.resume,
        progress=print,
    )
    return {
        "protocol_id": manifest.protocol_id,
        "model_label": label,
        "prediction_count": len(predictions),
        "predictions": str(output),
        "manifest": str(manifest_output),
        "metrics": str(metrics_output),
        "semantic_exact_match_count": metrics.semantic_exact_match_count,
        "semantic_exact_match_rate": metrics.semantic_exact_match_rate,
    }


def _runtime_contract(
    label: FinalModelLabel,
    base_model: str,
    max_new_tokens: int,
) -> FinalTestRuntimeContract:
    prompt_versions = {
        "A": STUDENT_SFT_PROMPT_VERSION,
        "B": STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
        "C": STUDENT_KD_PROMPT_VERSION,
    }
    input_contracts: dict[FinalModelLabel, FinalInputContract] = {
        "A": "medical_text_only",
        "B": "medical_text_only",
        "C": "medical_text_plus_ontology_context",
    }
    return FinalTestRuntimeContract(
        prompt_version=prompt_versions[label],
        input_contract=input_contracts[label],
        base_model=base_model,
        max_new_tokens=max_new_tokens,
    )


if __name__ == "__main__":
    raise SystemExit(main())
