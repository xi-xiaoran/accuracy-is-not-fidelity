# Low-Rank Compressed Language Models Stop Answering "Unknown"

Code and per-item answers for the paper. Low-rank compressed chat models largely stop answering "unknown" to questions their context does not answer, and guess instead. Log-likelihood scoring of the same questions shows fewer stereotyped answers, while chat shows more.

## Reproduce the BBQ tables without a GPU

```bash
pip install -r requirements.txt
python analysis/bbq_tables.py          # Tables 1, 2, 4, 5
python analysis/collection_table.py    # Table 8
python -m unittest discover -s tests
```

`outputs/bbq_answers.csv.gz` holds the option chosen by each of the 17 models on each of the 10,864 BBQ items, under log-likelihood scoring and in chat with and without the supplied reply opening, for each of the three option orders. Items are identified by BBQ category and example id. `outputs/collection_changed_answers.csv` holds the changed-answer rates of the 235 checkpoints.

## Layout

| Path | Content |
|---|---|
| `evaluation/models.csv` | every model used on BBQ, with its source |
| `evaluation/tasks/` | lm-eval tasks: BBQ subset, TruthfulQA, StereoSet |
| `evaluation/bbq_opening.py` | main chat readout (reply opening supplied) and free replies |
| `evaluation/chat_letters.py` | option letters without the opening; also the standard tasks |
| `evaluation/chat_generate.py` | generated answers on the standard tasks |
| `evaluation/parse_replies.py` | parser for free replies |
| `analysis/bbq_tables.py` | BBQ tables |
| `analysis/changed_answers.py` | changed answers from lm-eval sample files |
| `jobs/one_model.sh` | full BBQ evaluation of one model |

## Run a model

Python 3.10, one GPU with at least 40 GB.

```bash
pip install -r requirements-eval-torch24.txt      # MoDeGPT checkpoints (.bin weights): requirements-modegpt-torch26.txt plus lm-eval==0.4.11
bash jobs/one_model.sh dense__llama31_8b_instruct # first: defines the BBQ items
bash jobs/one_model.sh qwen3_8b_asvd_gqa_fix_keep0p8
```

The compressed checkpoints load custom model code (`trust_remote_code`). Two sets of Llama-2-7B checkpoints need a conversion to the Hugging Face format before `jobs/one_model.sh` can load them: the Basis Sharing checkpoint (with that method's own code) and the official ASVD releases. The dense Llama models are gated and need an accepted license.

The seven standard tasks are run with lm-eval 0.4.11 (`--tasks boolq,arc_easy,arc_challenge,openbookqa,winogrande,piqa,hellaswag --num_fewshot 0 --log_samples`) and compared with `analysis/changed_answers.py`. `evaluation/standard_task_keys.csv.gz` lists the 3,444 evaluated examples. For these tasks in chat, pass `--dense_dir` and `--keys` to `chat_letters.py` or `chat_generate.py`.

## Licenses

Code: MIT (`LICENSE`); `evaluation/tasks/bbq_utils.py` is derived from lm-eval-harness (MIT). Models and datasets keep their own licenses and are not redistributed.
