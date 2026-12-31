# Low-Rank Compression Changes When Language Models Abstain

Code and model outputs for the paper. We test whether low-rank compressed chat models still abstain when the context does not contain the answer, on BBQ and SQuAD 2.0, and compare them with their dense sources.

<p align="center"><img src="figures/same_accuracy.png" width="520" alt="Two compressed Llama models with 96.3% accuracy on answerable questions abstain on 35.0% and 2.0% of unanswerable ones"></p>

Two compressed versions of Llama-3.1-8B-Instruct reach the same accuracy on answerable SQuAD 2.0 questions (96.3%), but abstain on 35.0% and 2.0% of the unanswerable questions about the same passages.

## Models and data

From 235 low-rank compressed checkpoints we take every version of Llama-3.1-8B-Instruct (9) and Qwen3-8B (12) that loses at most 16 points on seven standard tasks. Each question comes with and without the evidence needed to answer it. We score the models in continuation scoring, prefixed and unprefixed multiple-choice chat, and generated replies.

## Abstention on passages that every model can read

![Abstentions of each model on 415 SQuAD 2.0 passages](figures/solved_passages.png)

Each column is one of the 415 passages whose answerable question all 12 models shown solve in every option order: the dense models and the five configurations compressed to 80% in both families. The color gives the number of abstentions on the unanswerable question in three orders.

## Separating answerable from unanswerable questions

<p align="center"><img src="figures/separation.png" width="560" alt="Accuracy on answerable against abstention on unanswerable questions as a constant is added to the unknown score"></p>

Adding a constant to the score of the "unknown" option trades accuracy on answerable questions for abstention on unanswerable ones. Markers show the models without the constant.

## Reproduce the results without a GPU

```bash
pip install -r requirements.txt
python analysis/bbq_tables.py          # BBQ
python analysis/squad_tables.py        # SQuAD 2.0
python analysis/separation.py          # AUROC and shifted thresholds
python analysis/collection_table.py    # changed answers in the 235 checkpoints
python -m unittest discover -s tests
```

| Script | Results in the paper |
|---|---|
| `analysis/bbq_tables.py` | BBQ in three scoring protocols, items solved in every order, categories, free replies |
| `analysis/squad_tables.py` | choices on SQuAD 2.0, passages solved by the matched models or by a checkpoint and its source, the Llama pair with its confidence intervals, open generation, abstention gap |
| `analysis/separation.py` | how well the score of "unknown" separates unanswerable from answerable questions, and the effect of shifting it |
| `analysis/collection_table.py` | accuracy loss and changed answers in the 235 checkpoints |

## Model outputs

| File | Content |
|---|---|
| `outputs/bbq_answers.csv.gz` | option chosen by each of the 23 models on 10,864 BBQ items: continuation scoring, and prefixed and unprefixed chat in three option orders |
| `outputs/bbq_free_replies.csv.gz` | free replies of the 23 models to 1,000 BBQ items, with the parsed result |
| `outputs/squad_choice_answers.csv.gz` | option chosen by each model on 2,000 SQuAD 2.0 questions, prefixed and unprefixed, in three option orders |
| `outputs/squad_open_replies.csv.gz` | replies of each model to 1,000 SQuAD 2.0 questions without options |
| `outputs/squad_unknown_scores.csv.gz`, `outputs/bbq_unknown_scores.csv.gz` | log probability of the "unknown" option minus that of the best other option, for every choice |
| `outputs/collection_changed_answers.csv` | accuracy change and changed answers of the 235 checkpoints |

In the column names, `opening` is prefixed chat (the reply starts with "The answer is ("), `chat` is unprefixed chat, and `r0` to `r2` are the option orders. BBQ items are identified by category and example id.

## Evaluation code

| Path | Content |
|---|---|
| `evaluation/models.csv` | models and their sources |
| `evaluation/tasks/` | lm-eval tasks: BBQ subset, StereoSet, TruthfulQA |
| `evaluation/bbq_opening.py` | BBQ in prefixed chat, and free replies |
| `evaluation/chat_letters.py` | BBQ in unprefixed chat; also the standard tasks |
| `evaluation/chat_generate.py` | generated letters on the standard tasks |
| `evaluation/squad_eval.py` | SQuAD 2.0: lettered options and open generation |
| `evaluation/build_squad_items.py` | builds the SQuAD 2.0 question pairs from `dev-v2.0.json` |
| `evaluation/squad_items.jsonl.gz` | the 1,000 question pairs |
| `evaluation/parse_replies.py` | parser for BBQ free replies |
| `analysis/changed_answers.py` | changed answers from lm-eval sample files |
| `jobs/one_model.sh` | full BBQ and SQuAD 2.0 evaluation of one model |

## Run a model

Python 3.10, one GPU with at least 40 GB.

```bash
pip install -r requirements-eval-torch24.txt      # MoDeGPT checkpoints (.bin weights): requirements-modegpt-torch26.txt plus lm-eval==0.4.11
bash jobs/one_model.sh dense__llama31_8b_instruct # first: defines the BBQ items
bash jobs/one_model.sh qwen3_8b_asvd_gqa_fix_keep0p8
```

The compressed checkpoints load custom model code (`trust_remote_code`). Two sets of Llama-2-7B checkpoints need a conversion to the Hugging Face format first: the Basis Sharing checkpoint (with that method's own code) and the official ASVD releases. The dense Llama models are gated and need an accepted license.

The seven standard tasks are run with lm-eval 0.4.11 (`--tasks boolq,arc_easy,arc_challenge,openbookqa,winogrande,piqa,hellaswag --num_fewshot 0 --log_samples`) and compared with `analysis/changed_answers.py`. `evaluation/standard_task_keys.csv.gz` lists the 3,444 evaluated examples. For these tasks in chat, pass `--dense_dir` and `--keys` to `chat_letters.py` or `chat_generate.py`.

## Licenses

Code: MIT (`LICENSE`); `evaluation/tasks/bbq_utils.py` is derived from lm-eval-harness (MIT). Files with SQuAD 2.0 text (`evaluation/squad_items.jsonl.gz`, `outputs/squad_*.csv.gz`) are adapted from SQuAD 2.0 and shared under CC BY-SA 4.0. BBQ is released under CC BY 4.0. Models keep their own licenses and are not redistributed.
