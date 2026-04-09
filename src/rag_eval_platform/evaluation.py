from __future__ import annotations

import csv
import json
import os
import uuid
import warnings
from pathlib import Path

from .embeddings import tokenize
from .models import EvalCaseResult, EvalRun, utc_now
from .service import RagService


def token_overlap(left: str, right: str) -> float:
    left_terms = set(tokenize(left))
    right_terms = set(tokenize(right))
    if not left_terms or not right_terms:
        return 0.0
    return round(len(left_terms & right_terms) / len(right_terms), 4)


class EvalRunner:
    def __init__(self, service: RagService, report_dir: str | Path = "reports") -> None:
        self.service = service
        self.report_dir = Path(report_dir)
        self.runs: dict[str, EvalRun] = {}

    def run(self, dataset_path: str, *, top_k: int = 5, include_ragas: bool = False) -> EvalRun:
        cases = self._load_cases(dataset_path)
        if not cases:
            raise ValueError(f"Evaluation dataset is empty: {dataset_path}")
        import logging
        _log = logging.getLogger(__name__)
        results: list[EvalCaseResult] = []
        for case in cases:
            try:
                response = self.service.query(case["question"], top_k=top_k, include_traces=False)
                retrieved_sources = [Path(citation.source).name for citation in response.citations]
                retrieved_contexts = [citation.text for citation in response.citations]
                expected_source = case["expected_source"]
                context_hit = any(_source_matches_expected(source, expected_source) for source in retrieved_sources)
                answer_overlap = token_overlap(response.answer, case["expected_answer"])
                results.append(
                    EvalCaseResult(
                        question=case["question"],
                        expected_source=expected_source,
                        expected_answer=case["expected_answer"],
                        answer=response.answer,
                        retrieved_sources=retrieved_sources,
                        retrieved_contexts=retrieved_contexts,
                        context_hit=context_hit,
                        retrieval_score=1.0 if context_hit else 0.0,
                        answer_overlap=answer_overlap,
                    )
                )
            except Exception as exc:
                _log.warning("Eval case skipped due to error (question=%r): %s", case.get("question", ""), exc)
                results.append(
                    EvalCaseResult(
                        question=case.get("question", ""),
                        expected_source=case.get("expected_source", ""),
                        expected_answer=case.get("expected_answer", ""),
                        answer=f"[eval error: {exc}]",
                        retrieved_sources=[],
                        retrieved_contexts=[],
                        context_hit=False,
                        retrieval_score=0.0,
                        answer_overlap=0.0,
                    )
                )
        metrics = {
            "context_precision_proxy": round(sum(item.retrieval_score for item in results) / len(results), 4),
            "answer_accuracy_proxy": round(sum(item.answer_overlap for item in results) / len(results), 4),
            "total_cases": float(len(results)),
        }
        if include_ragas:
            metrics.update(self._try_ragas_metrics(results))
        run = EvalRun(
            run_id=str(uuid.uuid4()),
            status="completed",
            created_at=utc_now(),
            dataset_path=dataset_path,
            total_cases=len(results),
            metrics=metrics,
            cases=results,
        )
        run.report_paths = self._write_reports(run)
        self.runs[run.run_id] = run
        return run

    def get(self, run_id: str) -> EvalRun | None:
        cached = self.runs.get(run_id)
        if cached is not None:
            return cached
        if Path(run_id).name != run_id:
            return None
        json_path = self.report_dir / f"{run_id}.json"
        if not json_path.exists():
            return None
        try:
            run = EvalRun.model_validate_json(json_path.read_text(encoding="utf-8"))
        except ValueError:
            return None
        self.runs[run.run_id] = run
        return run

    def _load_cases(self, dataset_path: str) -> list[dict[str, str]]:
        path = Path(dataset_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        with path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def _write_reports(self, run: EvalRun) -> dict[str, str]:
        self.report_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.report_dir / f"{run.run_id}.json"
        csv_path = self.report_dir / f"{run.run_id}.csv"
        paths = {"json": str(json_path), "csv": str(csv_path)}
        run.report_paths = paths
        json_path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "question",
                    "expected_source",
                    "context_hit",
                    "retrieval_score",
                    "answer_overlap",
                    "retrieved_sources",
                ],
            )
            writer.writeheader()
            for item in run.cases:
                row = item.model_dump()
                row["retrieved_sources"] = "|".join(item.retrieved_sources)
                writer.writerow({key: row[key] for key in writer.fieldnames})
        return paths

    def _try_ragas_metrics(self, results: list[EvalCaseResult]) -> dict[str, float]:
        """Run real Ragas metrics when explicitly requested, otherwise expose compatible proxies."""
        try:
            from ragas import EvaluationDataset, SingleTurnSample, evaluate  # type: ignore
        except ImportError:
            return {"ragas_available": 0.0}

        if os.getenv("RAGAS_LIVE", "0") != "1":
            return self._ragas_proxy_metrics(results, available=1.0)

        try:
            max_cases = int(os.getenv("RAGAS_MAX_CASES", str(len(results))))
            selected = results[:max_cases]
            dataset = EvaluationDataset(
                samples=[
                    SingleTurnSample(
                        user_input=item.question,
                        response=item.answer,
                        reference=item.expected_answer,
                        retrieved_contexts=item.retrieved_contexts,
                    )
                    for item in selected
                ]
            )
            from langchain_openai import ChatOpenAI  # type: ignore

            # The installed Ragas release exposes newer collection metrics, but its
            # evaluate() runner still expects the legacy Metric classes.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, message="Importing .* from 'ragas.metrics' is deprecated.*")
                from ragas.llms import LangchainLLMWrapper  # type: ignore
                from ragas.metrics import FactualCorrectness, Faithfulness, LLMContextRecall  # type: ignore
                from ragas.metrics import LLMContextPrecisionWithReference  # type: ignore

            llm = ChatOpenAI(
                model=os.getenv("OPENAI_EVAL_MODEL", "gpt-4.1"),
                api_key=os.getenv("OPENAI_API_KEY", "openai-compatible-local"),
                base_url=os.getenv("OPENAI_BASE_URL") or None,
                temperature=0,
                max_tokens=512,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, message="LangchainLLMWrapper is deprecated.*")
                evaluator_llm = LangchainLLMWrapper(llm)
            ragas_metrics = [
                LLMContextPrecisionWithReference(llm=evaluator_llm),
                LLMContextRecall(llm=evaluator_llm),
                Faithfulness(llm=evaluator_llm),
                FactualCorrectness(llm=evaluator_llm),
            ]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")
                evaluation = evaluate(
                    dataset=dataset,
                    metrics=ragas_metrics,
                )
            frame = evaluation.to_pandas()
            metric_map = {
                "ragas_context_precision": ("llm_context_precision_with_reference", "context_precision"),
                "ragas_context_recall": ("context_recall", "llm_context_recall"),
                "ragas_faithfulness": ("faithfulness",),
                "ragas_answer_correctness": ("factual_correctness", "answer_correctness", "correctness"),
            }
            metrics: dict[str, float] = {"ragas_available": 1.0, "ragas_live_cases": float(len(selected))}
            for output_name, column_names in metric_map.items():
                selected_column = next((column for column in column_names if column in frame), None)
                if selected_column is None:
                    selected_column = next(
                        (column for column in frame.columns if any(candidate in column for candidate in column_names)),
                        None,
                    )
                if selected_column is not None:
                    metrics[output_name] = round(float(frame[selected_column].mean()), 4)
            return metrics
        except Exception:
            metrics = self._ragas_proxy_metrics(results, available=1.0)
            metrics["ragas_live_failed"] = 1.0
            return metrics

    @staticmethod
    def _ragas_proxy_metrics(results: list[EvalCaseResult], *, available: float) -> dict[str, float]:
        retrieval_score = round(sum(item.retrieval_score for item in results) / len(results), 4)
        answer_overlap = round(sum(item.answer_overlap for item in results) / len(results), 4)
        return {
            "ragas_available": available,
            "ragas_context_precision_proxy": retrieval_score,
            "ragas_context_recall_proxy": retrieval_score,
            "ragas_answer_correctness_proxy": answer_overlap,
            "ragas_faithfulness_proxy": answer_overlap,
        }


def _source_matches_expected(source: str, expected_source: str) -> bool:
    return Path(source).name == expected_source or source == expected_source
