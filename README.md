# Multilingual aspect-based sentiment analysis

“The noodles were excellent, but the service was slow.” A single rating hides two opinions. Given a review and an aspect category, the task is to classify sentiment toward **that category** as positive, negative or neutral. In this invented example, food quality is positive and service is negative. These are expected labels for illustration.

Our team compared three ways to transfer an English classifier to German, Vietnamese and Chinese. I explored the data, preprocessed Chinese reviews, configured and trained models for the Chinese targets, and analyzed errors. The cross-language results belong to the team.

[Reported results](#reported-results) · [Filtering caveat](#what-survives-preprocessing) · [Experiment guide](#run-the-experiments) · [Prediction example](#predict-one-aspect)

## Three ways to represent the aspect

```mermaid
flowchart TD
    X[Review + known aspect] --> A[mBERT: encode separately]
    X --> B[XLM-R: encode as a pair]
    X --> C[mT5: prompt with both fields]
    A --> A1[Attention-pool aspect tokens]
    A1 --> A2[Attend to review and gate context]
    B --> B1[Mean-pool category tokens with a mask]
    B1 --> B2[Concatenate with CLS]
    A2 --> S[Three-class classifier]
    B2 --> S
    C --> C1[Score each candidate label]
    C1 --> C2[Lowest mean token loss]
    S --> Y[Positive, negative or neutral]
    C2 --> Y
```

| Model | Implementation choice |
|---|---|
| [AG-CAN](src/models/ag_can.py) | The aspect representation queries the review through multi-head attention. A learned gate combines context and aspect features. |
| [XLM-RoBERTa](src/models/xlmr.py) | A category mask isolates the aspect vector. Layer-wise learning rates let the classifier adapt faster than lower encoder layers. |
| [mT5](src/models/mt5.py) | Compare label strings by length-normalized loss, avoiding ambiguous free-form answers. |

## Reported results

Team course report, **24 June 2026**, Table 4.1 (p. 32) and Table 4.3 (p. 34). Values below were transcribed from the supplied report extract. Run-level predictions and checkpoints are unavailable for independent verification. **These are reported scores, not a new reproduction.**

| XLM-R Macro-F1 | German | Vietnamese | Chinese | Seeds |
|---|---:|---:|---:|---|
| Restaurant · S1 zero-shot | 70.1% | 72.8% | 73.2% | 42 |
| Phone · S1 zero-shot | 69.7% | 69.2% | 73.0% | 42 |
| Restaurant · S2 nominal 200-shot | — | — | **74.1 ± 1.7%** | 42, 123, 456 |

![Reported XLM-R zero-shot results by target language and domain](results/zero-shot.svg)

The unweighted average of the six rounded S1 scores is **71.33%**. Each language–domain pair contributes equally. The S2 result covers only Chinese restaurant reviews. The ± term is preserved as reported because the extract does not define its dispersion statistic. A direct subtraction from the six-cell average would mix different populations.

Check [the transcribed table](results/xlmr.csv), [split counts](corpus-audit.csv) and chart with Python 3.11 and the standard library.

```sh
python scripts/report_check.py
```

## What survives preprocessing

The 24 splits contain **32,372 aspect annotations before filtering**, across four languages and two domains. One review may contain multiple annotations. The archived [pipeline](src/data/dataset.py) excludes texts with fewer than three whitespace-separated tokens, then checks categories against English training data. Chinese text often lacks spaces.

- On the Chinese restaurant evaluation split, the length check alone removes 649 of 799 annotations, leaving **150** before category validation. Historical run manifests are unavailable, so the exact scored IDs are unknown.
- S2 draws 200 target annotations before filtering. A reconstruction of the saved preprocessing leaves 39, 45 and 36 target training annotations for seeds 42, 123 and 456 respectively. Those counts describe the pipeline, not recorded historical run sizes. Validation also uses target-language labels.
- Inspect per-class support and retained fractions before comparing languages. A useful follow-up would compare the saved filter with language-aware segmentation on a fixed evaluation set.

## Run the experiments

The [training driver](scripts/train.py) evaluates models on the target splits and writes metrics. The [evaluation script](scripts/eval.py) reads those saved results to generate summaries and figures. The following commands describe a fresh run with your own authorized data and weights. Training requires substantial compute.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt "transformers>=4.57,<5" "torch>=2.6" protobuf
```

In PowerShell activate with `.venv\Scripts\Activate.ps1`. Use the repository root for every command.

### Get the data from the publisher

Use the publisher's [M-ABSA dataset card](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA) to review provenance and terms. The version matched to this project is [521ab96](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA/tree/521ab96c3fc0acb4f844205d0e05382734fc89f2). The card labels the dataset Apache-2.0. Obtain the files directly from the publisher for authorized local use. With the Hugging Face CLI available, run:

```sh
hf download Multilingual-NLP/M-ABSA --repo-type dataset --revision 521ab96c3fc0acb4f844205d0e05382734fc89f2 --include "restaurant/en/*.txt" "restaurant/vi/*.txt" "restaurant/de/*.txt" "restaurant/zh/*.txt" "phone/en/*.txt" "phone/vi/*.txt" "phone/de/*.txt" "phone/zh/*.txt" --local-dir data/raw
```

Keep `train.txt`, `dev.txt` and `test.txt` under each domain/language directory. Review model terms before downloading. Start with one model and domain.

```sh
python scripts/prepare_data.py
python scripts/download_models.py --models xlmr
python scripts/train.py --setting s1 --models xlmr --domains restaurant --targets vi de zh --seeds 42
python scripts/train.py --setting s2 --models xlmr --domains restaurant --targets zh --n_values 200 --seeds 42 123 456
python scripts/train.py --setting s3 --models xlmr --domains restaurant --targets zh --seeds 42 123 456
python scripts/eval.py --results_dir outputs/results --fig_dir outputs/figures
```

S1 trains on English. Keep its checkpoint and results for S2 (English plus sampled target data, 50/100/200) and S3 (English plus full target training data). Both use English and target validation. Pass all three S2/S3 seeds explicitly because [config.yml](config.yml) lists only two. Repeat S1 with `--domains phone` for the other three cells. To compare architectures, download `mbert` and `mt5` and use model keys `ag_can` and `mt5`.

## Predict one aspect

After obtaining your own trusted S1 checkpoint, run this [CPU example](scripts/predict_xlmr.py) on a fictional Vietnamese review. Use the exact category string from the training vocabulary. Replace the path if your checkpoint is elsewhere.

```sh
python scripts/predict_xlmr.py --checkpoint outputs/checkpoints/xlmr/restaurant/s1/s1_seed42/best.pt --text "Món ăn ngon nhưng phục vụ chậm." --category "FOOD#QUALITY"
```

The script returns the requested category and the highest-scoring sentiment. Change the category to compare opinions within the same review. The example requires local weights and has not been verified with the original model.

The team implementation comes from source snapshot `9451d01`. The report checker and prediction CLI are portfolio additions. The repository includes no raw reviews, report PDF, trained weights or private experiment logs. The dataset's license applies to the publisher's dataset.
