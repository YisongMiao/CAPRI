# Official Implementation of "LLMs Infer Cultural Context but Fail to Apply It When Responding"

Our dataset is named Cultural and Pragmatic Response Inference (CAPRI).

Official implementation for our paper: LLMs Infer Cultural Context but Fail to Apply It When Responding. EMNLP 2026. Yisong Miao, Jian Zhu, Vered Shwartz. \
🤗 Dataset: [https://huggingface.co/datasets/yisongmiao/CAPRI](https://huggingface.co/datasets/yisongmiao/CAPRI) \
Paper PDF: [https://yisong.me/publications/emnlp26-CAPRI-CR.pdf](https://yisong.me/publications/emnlp26-CAPRI-CR.pdf) \
Slides: [https://yisong.me/publications/emnlp26-CAPRI-Slides.pdf](https://yisong.me/publications/emnlp26-CAPRI-Slides.pdf) \
Poster: [https://yisong.me/publications/emnlp26-CAPRI-Poster.pdf](https://yisong.me/publications/emnlp26-CAPRI-Poster.pdf)

## Installation 📀💻

```
git clone https://github.com/YisongMiao/CAPRI.git
cd CAPRI
conda create -n capri-qwen python=3.10
conda activate capri-qwen
pip install -r requirements/qwen.txt
```

Please use one environment per model family:

| Models | Requirements |
|---|---|
| Qwen3-VL-8B, Qwen3-VL-32B | `requirements/qwen.txt` |
| Gemma-4-E2B, Gemma-4-E4B, Gemma-4-31B | `requirements/gemma.txt` |
| Llama-3.2-11B-Vision | `requirements/llama.txt` |

The evaluation scripts only use the Python standard library, so any of these environments works for them.

## Step 1: Download the Dataset 📥💽

```
hf auth login
hf download yisongmiao/CAPRI --repo-type dataset --local-dir data/CAPRI
```

Logging in avoids Hugging Face's download rate limit, and is also needed for gated checkpoints (e.g. Llama-3.2).

## Step 2: Specify Your Path 🏎️🛣️

Please edit the paths at the top of [scripts/config.py](scripts/config.py):

```python
DATA_DIR = 'data/CAPRI'
MODEL_DIR = None   # None: download from HuggingFace; else a folder of checkpoints named as in CHECKPOINTS
OUTPUT_DIR = 'outputs/inference'
EVAL_DIR = 'outputs/eval'
```

## Step 3: Inference 🏃💬

```
python scripts/inference.py --models Qwen3-VL-8B --modes direct
```

- `--models`: `Qwen3-VL-8B`, `Qwen3-VL-32B`, `Gemma-4-E2B`, `Gemma-4-E4B`, `Gemma-4-31B`, or `Llama-3.2-11B-Vision`. Run each model family in its own environment (see Installation).
- `--modes`: `direct`, `cot`, `pcot` (Pragmatic CoT), or `all`. Llama runs in `direct` only.

`direct` runs both tasks, BG (infer the user's cultural background) and VQA (answer the visual question); `cot` and `pcot` run VQA. Each answer is saved as a JSON file under `OUTPUT_DIR/<model>/<mode>/`. We ran every model on a single GPU (NVIDIA H200).

## Step 4: Evaluation ☑️💯

```
python scripts/eval_objective.py --models Qwen3-VL-8B --modes direct
python scripts/eval_subjective.py --models Qwen3-VL-8B --modes direct
python scripts/eval_prior.py --models Qwen3-VL-8B --modes direct
```

The scripts take the same `--models` and `--modes` as inference, plus `--models all` (`eval_prior.py`: `direct` only), and write CSV files (in %) to `EVAL_DIR/<model>/<mode>/`:

| File | Content | Paper |
|---|---|---|
| `objective.csv` | BG and VQA accuracy | RQ1–RQ3 |
| `prior_BG.csv`, `prior_VQA.csv` | answers without cultural cues (Null) | RQ4 |
| `subjective_D_Inter.csv` | D_Inter (inter-culture divergence) | RQ5 |
| `subjective_D_Impl_D_Expl.csv` | D_Impl and D_Expl (cue divergence) per culture | RQ6 |

## Citations 📜📝
If you find our work interesting, you are most welcome to try our dataset/codebase. \
Please kindly cite our research if you have used our dataset/codebase:

```
@inproceedings{miao-etal-2026-llms,
    title = "{LLM}s Infer Cultural Context but Fail to Apply It When Responding",
    author = "Miao, Yisong  and
      Zhu, Jian  and
      Shwartz, Vered",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.1943/",
    pages = "44208--44233",
    ISBN = "979-8-89176-459-0",
    abstract = "Recent work has shown that LLMs overrepresent dominant cultures, particularly Western ones, while marginalizing others. We investigate whether this affects models' ability to generate culturally adapted responses by evaluating their use of local measurement units based on the user{'}s perceived cultural background. We introduce Cultural and Pragmatic Response Inference (CAPRI), a dataset of conversations with varying levels of cultural cues. Experiments with state-of-the-art LLMs show that models can infer cultural background and recall relevant conventions, but often fail to utilize the information to adapt their answers to the relevant cultural conventions, unless explicitly prompted to perform the tasks sequentially. We further evaluate adaptation to the interpretation of time and quantity expressions, two subjective language grounding dimensions that are affected by culture. We find that models increasingly adapt their answers as cultural cues accumulate, but their priors are not culture-neutral, sometimes aligning with the model{'}s country of origin. Overall, CAPRI provides a resource for future research aimed at narrowing the gap between cultural knowledge and culturally adaptive language generation."
}
```

## Contact 📤📥
If you have questions or bug reports, please raise an issue or contact us directly via the email:\
Email address: 🐿@🐰\
where 🐿️=`yisong`, 🐰=`u.nus.edu`

## License 🪪🪪
Our code is released under the [CC BY 4.0](LICENSE) license. For the dataset (conversations and images), please refer to the licenses on the [dataset card](https://huggingface.co/datasets/yisongmiao/CAPRI).
