# FinLens Error Analysis — Proposed: FinLens

- **Total Examples**: 60
- **Total Failures**: 16

## Primary Failure Categories
| Category | Count |
|---|---|
| abstention_error | 9 |
| generation_hallucination | 7 |

## Granular Sub-Categories
| Sub-Category | Count |
|---|---|
| arithmetic_error | 4 |
| confidence_calibration_failure | 1 |
| incorrect_abstention | 9 |
| unsupported_generation | 2 |

## Sample Failure Cases
- **q24** (`generation_hallucination` / `unsupported_generation`): What was NVIDIA's total revenue in fiscal year 2026? — Correct evidence retrieved, but generator produced an incorrect numerical claim.
- **q25** (`generation_hallucination` / `unsupported_generation`): What was NVIDIA's total revenue in fiscal year 2025? — Correct evidence retrieved, but generator produced an incorrect numerical claim.
- **q31** (`generation_hallucination` / `arithmetic_error`): What was Apple's total net sales in 2025 compared with 2024? — Evidence retrieved, but derived calculation or comparison was inaccurate.
- **q32** (`generation_hallucination` / `arithmetic_error`): What percentage did Apple's operating income change between 2024 and 2025? — Evidence retrieved, but derived calculation or comparison was inaccurate.
- **q33** (`abstention_error` / `incorrect_abstention`): What was the percentage change in Apple's operating income between 2025 and 2026? — Required evidence was retrieved, yet system abstained (confidence=0.59).
- **q36** (`generation_hallucination` / `arithmetic_error`): What was the percentage change in Apple's R&D expenses between 2025 and 2026? — Evidence retrieved, but derived calculation or comparison was inaccurate.
- **q37** (`abstention_error` / `incorrect_abstention`): What was Apple's net income in 2026 compared with 2025? — Required evidence was retrieved, yet system abstained (confidence=0.61).
- **q38** (`abstention_error` / `incorrect_abstention`): What was the percentage change in Microsoft's total revenue between 2025 and 2026? — Required evidence was retrieved, yet system abstained (confidence=0.53).
- **q39** (`abstention_error` / `incorrect_abstention`): What was the percentage change in Microsoft's operating income between 2025 and 2026? — Required evidence was retrieved, yet system abstained (confidence=0.52).
- **q40** (`generation_hallucination` / `arithmetic_error`): What was Microsoft's net income in 2026 compared with 2024? — Evidence retrieved, but derived calculation or comparison was inaccurate.
- **q44** (`abstention_error` / `incorrect_abstention`): What was NVIDIA's net income in 2026 compared with 2025? — Required evidence was retrieved, yet system abstained (confidence=0.51).
- **q45** (`abstention_error` / `incorrect_abstention`): Which Apple geographic segment contributed the largest increase in net sales between 2025 and 2026, and by how much? — Required evidence was retrieved, yet system abstained (confidence=0.57).
- **q46** (`abstention_error` / `incorrect_abstention`): Which Apple product or service category contributed the largest increase in net sales between 2025 and 2026, and by how much? — Required evidence was retrieved, yet system abstained (confidence=0.58).
- **q47** (`abstention_error` / `incorrect_abstention`): Which Microsoft business segment contributed the largest increase in revenue between 2025 and 2026, and by how much? — Required evidence was retrieved, yet system abstained (confidence=0.46).
- **q48** (`abstention_error` / `incorrect_abstention`): What was Microsoft's Productivity and Business Processes operating income in 2026 compared with 2025? — Required evidence was retrieved, yet system abstained (confidence=0.51).