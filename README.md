# Do LLMs Actually Use What You Give Them?

Code, data files and results for our CSCI 680 (NLP, William & Mary) final project on **faithfulness in legal question answering** with [ContractNLI](https://stanfordnlp.github.io/contract-nli/). Authors: Aryan Samantaray, Biraj Silwal.

We ask two open-weight models, Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, to label a hypothesis about a non-disclosure agreement (Entailment, Contradiction or NotMentioned) and to quote the supporting text. An answer is *faithful* if every quote is verbatim and overlaps the annotated evidence. We compare three versions of each contract:

| Condition | What changes | Correct answer |
|---|---|---|
| `D` | original contract | gold label |
| `Dc` (D^c) | every gold evidence span rewritten to imply the opposite label | the opposite label |
| `Dr` (D^r) | every gold evidence span deleted | NotMentioned, no quote |

The final report is in `report/` (add the PDF here).

## Headline results

Faithfulness (%), from `results/analysis.md`:

| Model | D (n=178) | D^c (n=120) | D^r (n=94) |
|---|---|---|---|
| Qwen2.5-7B-Instruct | 28.7 | 27.5 | 95.7 |
| Llama-3.1-8B-Instruct | 48.9 | 40.8 | 38.3 |

The paired tests (exact McNemar, Holm-corrected), the genuine-conflict subset analysis and the failure breakdowns are in `results/analysis.md` and `results/analysis.json`. Read the report before quoting these numbers: the D^r definition of "faithful" (correct abstention) differs from the D and D^c definition (verbatim, overlapping quotes).

## Repository layout

| Path | Contents |
|---|---|
| `common.py`, `data.py`, `prompts.py`, `edits.py` | paths, labels and model presets; dataset loading; the fixed prompts; span editing |
| `sample.py`, `build_dr.py`, `draft_dc.py`, `verify.py` | sampling, D^r construction, D^c drafting, 14B verifier |
| `review_sheet.py`, `import_review.py`, `agreement.py` | review sheets, importing verdicts, Cohen's kappa |
| `closed_book.py`, `run_conditions.py`, `scoring.py`, `analyze.py`, `model.py`, `llm_factory.py` | priors, main runs, scoring, analysis, model loading |
| `diagnose_quotes.py`, `pilot_dr.py`, `prerun_D.py` | diagnostics and pilots used during development |
| `colab_runner.ipynb` | the whole pipeline as a Colab notebook |
| `tests/smoke_test.py` | end-to-end test with a stub model (no GPU, no data download) |
| `build/sample.jsonl` | the 180 sampled pairs (seed 0) |
| `review/` | the review sheets and verdicts (see below) |
| `results/` | closed-book priors, per-pair model outputs for both models, and the final analysis |

The ContractNLI data is **not** in this repository. `download_data.py` fetches it (CC BY 4.0, Koreeda and Manning, 2021).

## Requirements

- Python 3.10+, a CUDA GPU for the model runs (we used one Colab T4), `pip install -r requirements.txt`.
- 4-bit loading (`--load-4bit`) needs `bitsandbytes>=0.46.1`. All reported results use 4-bit NF4 weights with fp16 compute.
- Llama-3.1 is gated on Hugging Face. We ran the same weights from the `NousResearch/Meta-Llama-3.1-8B-Instruct` mirror, which needs no login. `common.py` still names `meta-llama/Llama-3.1-8B-Instruct`, and the notebook swaps it with one `sed` command. To use the official repo, accept the license and log in with `huggingface-cli login`.

## Quick check (no GPU)

```
pip install -r requirements.txt
python tests/smoke_test.py
```

## Reproducing the pipeline

The easiest way is `colab_runner.ipynb` (T4 runtime). It sets the three environment variables below to Google Drive folders so that work survives a disconnect:

```
export CNLI_DATA=/content/drive/MyDrive/cnli/data
export CNLI_RESULTS=/content/drive/MyDrive/cnli/results
export CNLI_BUILD=/content/drive/MyDrive/cnli/build
```

The scripts, in order. Every long script is resumable: rerun the same command after a disconnect.

1. `python download_data.py`
2. `python closed_book.py --model qwen --load-4bit`, then `--model llama --load-4bit`. Five samples at T=0.7 per hypothesis; a prior is firm if at least 4 of 5 agree.
3. `python sample.py`. 180 Entailment/Contradiction pairs from the test split, stratified by hypothesis and label, seed 0; 20 shared pairs and 20 pilot pairs.
4. `python build_dr.py` for D^r.
5. `python draft_dc.py --load-4bit --pilot-only`, inspect, then `python draft_dc.py --load-4bit` for D^c drafts.
6. `python verify.py --cond dr --load-4bit` and `--cond dc`. The 14B verifier flags items and never discards them.
7. `python review_sheet.py`, then each reviewer fills the `verdict` column of their sheets.
8. `python import_review.py --dc-sheets "<glob>" --dr-sheets "<glob>"` writes `build/final_pairs.jsonl`. `python agreement.py --sheets ...` gives Cohen's kappa.
9. `python run_conditions.py --model qwen --load-4bit`, then `--model llama --load-4bit` (`--pilot-only` first; `--max-calls N` splits a long run).
10. `python analyze.py` writes `results/analysis.md` and `results/analysis.json`.

Models and settings: main runs use greedy decoding, 28,000 input tokens, 512 output tokens, and the one fixed prompt in `prompts.py`; the faithfulness threshold is token precision 0.5 (`--tau`, `--overlap`). The drafter and verifier are Qwen2.5-14B-Instruct in 4-bit.

## How the data was reviewed

- **D^c.** The rewrites were drafted by a rule-based modal flip or by the 14B model, then reviewed by a human who chose `pass`, `revise` (with replacement text) or `discard`. Each draft was reviewed by one author, except 20 shared pairs that both authors judged. 78 passed, 43 were revised and 59 discarded of 180.
- **D^r.** The deletions were confirmed by the 14B verifier (it must answer NotMentioned on the reduced contract) and a repeated-text check. This is verifier-based. A random 25% sample (24 items) was checked by hand for whether the removed text supports the hypothesis (`review/review_dr_spotcheck_removed_text.xlsx`); that check does not test for support elsewhere in the contract.
- **Agreement on the shared 20 D^c pairs.** `review/review_dc_aryan_firstpass_shared20.csv` holds Aryan's first-pass verdicts, `review_dc_aryan_done.csv` the final ones, and `review_dc_biraj_independent_sheet.csv` Biraj's independent sheet (one shared verdict is still missing). `review_dc_biraj_done.csv` contains the same shared verdicts as Aryan's final sheet and is not an independent judgment. The report gives the kappa values and how they were computed.

## Known issues and caveats

- Some outputs dropped the closing brace of the JSON. `scoring.parse_response` now repairs this, and the reported results come from a rerun with the fix (notebook section 8). Five Qwen outputs (1.3% of 392) and eight Llama outputs (2.0%) remain unparsed and count as unfaithful.
- Three runs on two pairs from one long contract ran out of GPU memory and are skipped, so D has 178 pairs and D^c has 120 rather than 121.
- The `faithful` definition in D^r (correct abstention) differs from D and D^c.
- Small samples (94 to 178 pairs; 22 to 46 in the subsets), 4-bit weights, one prompt, and two models. See the Limitations section of the report.
- The `.bak` files created by the rescoring step are not included.

## License

Code: MIT (see `LICENSE`). ContractNLI and the contract text quoted in the review sheets belong to their original authors and are covered by the dataset's CC BY 4.0 license.
