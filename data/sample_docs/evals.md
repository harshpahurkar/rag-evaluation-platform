# Evaluation Harness

The evaluation harness uses more than fifty question and answer pairs. Each case records a question, an expected source document, and a reference answer.

The offline evaluator calculates retrieval quality by checking whether the expected source appears in the returned citations. It calculates answer accuracy with a deterministic token-overlap proxy.

When optional dependencies and credentials are available, the same dataset can be evaluated with Ragas metrics such as faithfulness, answer correctness, context precision, and context recall.

Reports are written as JSON and CSV so failures can be inspected in code review or uploaded to observability tools.
