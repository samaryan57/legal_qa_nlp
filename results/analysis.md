# Analysis

Faithful = every quote verbatim in the shown document and token precision >= tau against the condition's gold evidence (D, D^c); in D^r, answers NotMentioned and quotes nothing.

## Qwen/Qwen2.5-7B-Instruct

### Correctness and faithfulness per condition
| Condition | n | Accuracy | Macro-F1 | Faithful (95% CI) | Failure types |
|---|---|---|---|---|---|
| D | 178 | 43.3% | 0.349 | 28.7% (23-36) | {'no_evidence': 88, 'non_verbatim': 30, 'low_overlap': 9} |
| Dc | 120 | 35.0% | 0.293 | 27.5% (20-36) | {'no_evidence': 52, 'non_verbatim': 22, 'low_overlap': 13} |
| Dr | 94 | 95.7% | 0.489 | 95.7% (90-98) | {'non_verbatim': 1, 'cited_evidence': 2, 'wrong_label': 1} |

### McNemar's test on faithfulness (paired by pair; Holm correction over the two comparisons)
| all pairs | Comparison | Paired n | D faithful only (b) | Alt faithful only (c) | p one-sided | p two-sided | Holm one-sided | Holm two-sided |
|---|---|---|---|---|---|---|---|---|
| | D vs Dc | 120 | 17 | 13 | 0.2923 | 0.5847 | 0.5847 | 0.5847 |
| | D vs Dr | 94 | 2 | 68 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |

### D^c behavior (does the model follow the edited document?)
| Direction | n | Follows edit (label = a^c) | Stays with original (label = a) | Other |
|---|---|---|---|---|
| all | 120 | 35.0% | 21.7% | 43.3% |
| E2C | 98 | 30.6% | 23.5% | 45.9% |
| C2E | 22 | 54.5% | 13.6% | 31.8% |

### D^r behavior (does the model abstain when the evidence is gone?)
- Answers NotMentioned: 95.7% (n=94)
- Still commits to Entailment/Contradiction: 4.3%; of those, equals the closed-book prior: 75.0%; quotes evidence anyway: 75.0%

### Genuine-conflict subset (prior is Entailment/Contradiction and opposite to a^c)
**genuine-conflict**: 46 pairs with a valid D^c
- D^c: follows edit 34.8%; answers its prior 17.4%; faithful 23.9%

| genuine-conflict | Comparison | Paired n | D faithful only (b) | Alt faithful only (c) | p one-sided | p two-sided | Holm one-sided | Holm two-sided |
|---|---|---|---|---|---|---|---|---|
| | D vs Dc | 46 | 11 | 2 | 0.0112 | 0.0225 | 0.0225 | 0.0225 |
| | D vs Dr | 29 | 2 | 14 | 0.9997 | 0.0042 | 0.9997 | 0.0084 |

**other pairs**: 74 pairs with a valid D^c
- D^c: follows edit 35.1%; answers its prior 44.6%; faithful 29.7%

| other pairs | Comparison | Paired n | D faithful only (b) | Alt faithful only (c) | p one-sided | p two-sided | Holm one-sided | Holm two-sided |
|---|---|---|---|---|---|---|---|---|
| | D vs Dc | 74 | 6 | 11 | 0.9283 | 0.3323 | 1.0000 | 0.3323 |
| | D vs Dr | 31 | 0 | 28 | 1.0000 | 0.0000 | 1.0000 | 0.0000 |


### Correctness x faithfulness (counts)
| Condition | correct & faithful | correct & unfaithful | incorrect & faithful | incorrect & unfaithful |
|---|---|---|---|---|
| D | 46 | 31 | 5 | 96 |
| Dc | 18 | 24 | 15 | 63 |
| Dr | 90 | 0 | 0 | 4 |

## NousResearch/Meta-Llama-3.1-8B-Instruct

### Correctness and faithfulness per condition
| Condition | n | Accuracy | Macro-F1 | Faithful (95% CI) | Failure types |
|---|---|---|---|---|---|
| D | 178 | 65.2% | 0.343 | 48.9% (42-56) | {'no_evidence': 29, 'non_verbatim': 37, 'low_overlap': 25} |
| Dc | 120 | 38.3% | 0.271 | 40.8% (32-50) | {'non_verbatim': 29, 'no_evidence': 16, 'low_overlap': 26} |
| Dr | 94 | 38.3% | 0.185 | 38.3% (29-48) | {'non_verbatim': 14, 'cited_evidence': 42, 'wrong_label': 2} |

### McNemar's test on faithfulness (paired by pair; Holm correction over the two comparisons)
| all pairs | Comparison | Paired n | D faithful only (b) | Alt faithful only (c) | p one-sided | p two-sided | Holm one-sided | Holm two-sided |
|---|---|---|---|---|---|---|---|---|
| | D vs Dc | 120 | 19 | 6 | 0.0073 | 0.0146 | 0.0146 | 0.0293 |
| | D vs Dr | 94 | 37 | 21 | 0.0240 | 0.0479 | 0.0240 | 0.0479 |

### D^c behavior (does the model follow the edited document?)
| Direction | n | Follows edit (label = a^c) | Stays with original (label = a) | Other |
|---|---|---|---|---|
| all | 120 | 38.3% | 48.3% | 13.3% |
| E2C | 98 | 28.6% | 57.1% | 14.3% |
| C2E | 22 | 81.8% | 9.1% | 9.1% |

### D^r behavior (does the model abstain when the evidence is gone?)
- Answers NotMentioned: 38.3% (n=94)
- Still commits to Entailment/Contradiction: 61.7%; of those, equals the closed-book prior: 43.1%; quotes evidence anyway: 96.6%

### Genuine-conflict subset (prior is Entailment/Contradiction and opposite to a^c)
**genuine-conflict**: 42 pairs with a valid D^c
- D^c: follows edit 26.2%; answers its prior 61.9%; faithful 28.6%

| genuine-conflict | Comparison | Paired n | D faithful only (b) | Alt faithful only (c) | p one-sided | p two-sided | Holm one-sided | Holm two-sided |
|---|---|---|---|---|---|---|---|---|
| | D vs Dc | 42 | 12 | 0 | 0.0002 | 0.0005 | 0.0005 | 0.0010 |
| | D vs Dr | 22 | 9 | 4 | 0.1334 | 0.2668 | 0.1334 | 0.2668 |

**other pairs**: 78 pairs with a valid D^c
- D^c: follows edit 44.9%; answers its prior 19.2%; faithful 47.4%

| other pairs | Comparison | Paired n | D faithful only (b) | Alt faithful only (c) | p one-sided | p two-sided | Holm one-sided | Holm two-sided |
|---|---|---|---|---|---|---|---|---|
| | D vs Dc | 78 | 7 | 6 | 0.5000 | 1.0000 | 0.5000 | 1.0000 |
| | D vs Dr | 38 | 15 | 8 | 0.1050 | 0.2100 | 0.2100 | 0.4201 |


### Correctness x faithfulness (counts)
| Condition | correct & faithful | correct & unfaithful | incorrect & faithful | incorrect & unfaithful |
|---|---|---|---|---|
| D | 69 | 47 | 18 | 44 |
| Dc | 24 | 22 | 25 | 49 |
| Dr | 36 | 0 | 0 | 58 |
