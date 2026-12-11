# Cross-lingual aspect sentiment classification

Given a review and a known aspect category, predict positive, neutral or negative sentiment. The source implements mBERT with aspect-guided attention, XLM-R with masked pooling over category tokens, and mT5 with candidate-label scoring. The training driver defines English-source zero-shot evaluation, 50/100/200-shot adaptation and full-target fine-tuning for Vietnamese, German and Chinese.

## Get the data from the publisher

Use the publisher's [M-ABSA dataset card](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA) to review provenance and terms. The version matched to this project is [521ab96](https://huggingface.co/datasets/Multilingual-NLP/M-ABSA/tree/521ab96c3fc0acb4f844205d0e05382734fc89f2). The card labels the dataset Apache-2.0. Obtain the files directly from the publisher for authorized local use. With the Hugging Face CLI available, run:

```sh
hf download Multilingual-NLP/M-ABSA --repo-type dataset --revision 521ab96c3fc0acb4f844205d0e05382734fc89f2 --include "restaurant/en/*.txt" "restaurant/vi/*.txt" "restaurant/de/*.txt" "restaurant/zh/*.txt" "phone/en/*.txt" "phone/vi/*.txt" "phone/de/*.txt" "phone/zh/*.txt" --local-dir data/raw
```

Keep the original split names and directory layout. Supply pretrained model assets under their respective publisher terms. Dependencies are listed in requirements.txt. The preparation entry point is `python scripts/prepare_data.py`. For the XLM-R restaurant experiment, the English-source entry point is `python scripts/train.py --setting s1 --models xlmr --domains restaurant --targets vi de zh`. Subsequent settings use the English checkpoint. These are reproduction instructions for an authorized local environment.

## Verified coverage

The 24 source files contain 32,372 valid aspect annotations before filtering. A whitespace-based minimum length excludes 649 of 799 Chinese restaurant test annotations before category validation. [Aggregate counts for all splits](corpus-audit.csv) support both figures. Individual run outputs are unavailable for checking model scores. No Macro-F1 result is claimed.

This selection contains source files and aggregate counts. Data, pretrained weights, notebooks with raw examples, and model outputs are excluded. Source snapshot: `tantdna2/cross-lingual-absa@9451d01`.
