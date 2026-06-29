# KoshurOCR

> A multi-generation OCR research program for Kashmiri Nastaliq — five major architectural iterations across roughly 11 experimental cycles, culminating in a ~673K-sample training ecosystem and a documented finding about the bottleneck shifting from visual representation to autoregressive decoding.

[![HuggingFace](https://img.shields.io/badge/🤗-Model_(private)-FFD21E)](https://huggingface.co/Faizaniqbal)
[![Companion Dataset](https://img.shields.io/badge/Dataset-Koshur--Pixel-7C3AED)](https://github.com/Faizaniqbal52/Koshur-Pixel)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue)](LICENSE)

> **Status:** model weights currently private. Code, methodology, evaluation, and lessons learned are public.

---

## The Problem

OCR for Kashmiri Nastaliq is one of the hardest open script-OCR problems among the major South Asian languages:

- **Contextual ligatures.** Letters change shape based on position and neighbors; the same logical character has many visual forms.
- **Dense glyph stacking.** Vertical baseline drift and overlapping descenders make line segmentation unreliable.
- **Orthographic variability.** Same word can be written multiple acceptable ways; dialect spellings co-occur.
- **No public training data of meaningful scale.** Existing Urdu Nastaliq corpora help with the script but transfer poorly to Kashmiri vocabulary and orthographic conventions.

A working KoshurOCR is a prerequisite for digitizing the ~century of Kashmiri literary, journalistic, and administrative text that currently sits only on paper or in InPage-format documents.

## Motivation

This repository documents an honest, multi-year research progression. The model architecture changed five times. Some iterations failed. The most useful single result was a **negative finding** that re-pointed the entire research program — and that finding is the kind of evidence recruiters and reviewers actually want to see.

## Research Questions

- **RQ1.** Can transformer-based OCR architectures learn low-resource Kashmiri Nastaliq from limited supervision?
- **RQ2.** What is the dominant performance bottleneck in Nastaliq OCR — visual representation, sequence modeling, or autoregressive decoding?
- **RQ3.** Can heterogeneous supervision (synthetic + real, line-level + word-level) improve generalization under low-resource constraints?

## Research Program: Five Architectural Generations

```mermaid
flowchart LR
    V1[v1: CNN<br/>baseline] --> V2[v2: CRNN + CTC]
    V2 --> V3[v3: PARSeq<br/>ViT + permuted AR]
    V3 --> V4[v4: TrOCR<br/>seq2seq]
    V4 --> V5[v5: Arabic-TrOCR<br/>foundation]
```

| Gen | Architecture | Dataset | What worked | What broke |
|---|---|---|---|---|
| **v1** | CNN → FC → character prediction | ~10K word images | Learned local glyph patterns | No sequence understanding · failed on long contextual ligatures |
| **v2** | CNN → BiLSTM → CTC decoder | 69,434 word images | Sequence modeling unlocked basic OCR · big jump over v1 | CTC plateaued on overlapping ligatures · long words · irregular handwriting |
| **v3** | ViT encoder → permuted autoregressive decoder (PARSeq) | 69K words | Stronger sequence prior · best SOTA scene-text result outside Nastaliq | Did not generalize to Nastaliq layout · performance plateau persisted |
| **v4** | TrOCR (Microsoft) — initial port | 69K + early synthetic | Seq2seq transformer OCR — first true encoder-decoder result | Tokenizer mismatch · weak Kashmiri character support · dataset quality issues |
| **v5** | `RayR1/trocr-base-arabic-handwritten` → fine-tuned | 69K local + 603K HF + Koshur Pixel = **~673K total samples** | Best results · scales with heterogeneous data | **Decoder sequence collapse** under long sequences (see below) |

Across roughly 11 experimental cycles inside these five generations, this research program systematically eliminated entire architecture families (pure CNN, CTC-based, plain ViT decoders) as inadequate for Nastaliq OCR — independent of dataset size.

Full per-version analysis: [`docs/history.md`](docs/history.md).

## The Key Finding — Decoder Sequence Collapse

After v5, model evaluation revealed a systematic asymmetry:

```
GT:    یہ ایک طویل جملہ ہے جس میں 85 حروف ہیں
Pred:  یہ ایک طویل جملہ … (~29 chars, truncated)

GT:    36-character line
Pred:  4-character truncation

GT:    51-character line
Pred:  14-character truncation
```

**Interpretation.** The visual encoder learns Kashmiri Nastaliq glyph structure adequately. The decoder terminates sequences prematurely under heterogeneous supervision (synthetic + real + line-level + word-level mixed). The dominant bottleneck shifted: it is no longer visual representation learning, it is robust long-sequence autoregressive decoding.

> *"The primary bottleneck in Kashmiri Nastaliq OCR is no longer visual representation learning but robust long-sequence autoregressive decoding under heterogeneous supervision."*

This re-pointed Phase 2 of the research program toward decoder-side interventions (length-aware sampling, supervised forcing, mixed-granularity curriculum learning) rather than larger encoders or more data.

Full failure analysis: [`docs/decoder-collapse.md`](docs/decoder-collapse.md).

## Methodology

```mermaid
flowchart TB
    A1[InPage + PDF<br/>raw documents] --> B1[Document segmentation]
    A2[Web-scraped<br/>Nastaliq] --> B2[Cleaning + filtering]
    A3[Koshur Pixel<br/>synthetic] --> B3[Augmentation pipeline]
    B1 --> C[Heterogeneous corpus<br/>673K samples]
    B2 --> C
    B3 --> C
    C --> D[v5 training:<br/>Arabic-TrOCR fine-tune]
    D --> E[Evaluation:<br/>character error rate ·<br/>word error rate ·<br/>line-level CER]
    E --> F[Diagnostic:<br/>decoder-length analysis]
    F --> G[Findings:<br/>decoder sequence collapse]
```

- **Base for v5:** `RayR1/trocr-base-arabic-handwritten` — chosen because Arabic handwritten OCR is the closest available pre-training distribution to Kashmiri Nastaliq.
- **Training:** PyTorch + Hugging Face Transformers, fp16 on a single GPU.
- **Evaluation:** Character Error Rate (CER), Word Error Rate (WER), per-length CER bins, qualitative native-speaker review on a held-out set.

## Datasets

| Source | Size | Granularity | Notes |
|---|---|---|---|
| Local curated | 69,434 | word-level | Hand-aligned from KS literary/journalistic sources |
| Hugging Face Arabic+Urdu OCR | 603,569 | word-level | Used for transfer pre-training; not Kashmiri-specific |
| Koshur Pixel (companion dataset) | 613,078 | word + line | Synthetic, 25+ augmentation strategies — see [Koshur Pixel](https://github.com/Faizaniqbal52/Koshur-Pixel) |
| **Total ecosystem** | **~673K** | mixed | Used across the v5 training regime |

The Koshur Pixel dataset is the published companion artifact (arXiv:2606.23144).

## Architecture (v5)

```mermaid
flowchart LR
    Img[Document<br/>image] --> Patch[Patch embedding<br/>ViT encoder]
    Patch --> Enc[12-layer<br/>Transformer encoder]
    Enc --> Cross[Cross-attention]
    Cross --> Dec[6-layer<br/>Transformer decoder]
    Dec --> Tok[Tokenizer<br/>Arabic + Kashmiri extensions]
    Tok --> Out[Predicted<br/>character sequence]
```

## Reproducing the Results

```bash
git clone https://github.com/Faizaniqbal52/KoshurOCR.git
cd KoshurOCR
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run the evaluation harness on a sample document
python eval/run_ocr.py --image samples/page_001.png

# Reproduce the decoder-length diagnostic
python diagnostics/sequence_length_analysis.py
```

The Koshur Pixel synthetic dataset is publicly reproducible from its own repository.
Local and HF datasets used in v5 are subject to source-license restrictions and are not redistributable in full; see `docs/dataset-access.md`.

## Failure Cases

- **Decoder sequence collapse on long lines (>40 chars).** Dominant remaining failure mode.
- **Handwritten input.** v5 base is handwritten-Arabic, but Kashmiri handwritten samples are scarce.
- **Skewed and rotated pages.** No explicit deskew preprocessing; degraded angles drop CER significantly.
- **Mixed-script lines (KS + Urdu + English).** Decoder frequently truncates at script boundary.

## Lessons Learned

- **Visual representation learning was not the primary bottleneck.** It was tempting to assume the encoder needed more data; diagnostics showed otherwise.
- **Decoder sequence collapse dominated late-stage performance.** A targeted intervention is more leverage than a larger encoder.
- **Dataset heterogeneity helps to a point, then hurts.** Mixing word-level and line-level supervision improved transfer initially but contributed to the length-collapse pathology.
- **CTC-based architectures plateaued early; seq2seq foundations scaled further.** This is now a deliberate inductive prior, not an empirical surprise.
- **A negative finding can be more useful than a positive one.** The decoder-collapse diagnostic re-pointed the entire research program and is more publishable than another +0.5% CER gain.

## Future Work

- Length-aware decoder objectives (length-penalty, length-prediction auxiliary head).
- Curriculum learning: short → long sequences during fine-tuning.
- Joint training with KoshurAI to bootstrap a document-translation pipeline.
- Public release of v5 weights pending decoder-collapse remediation.

## Limitations

- v5 weights are currently private; the public artifacts are this code, the methodology, and the Koshur Pixel companion dataset.
- Evaluation is run on internal held-out test sets; a public Kashmiri OCR benchmark does not yet exist.
- Native-speaker evaluation is small-scale (N < 20); larger studies are planned.

## Related Work in this Research Program

- [**Koshur Pixel**](https://github.com/Faizaniqbal52/Koshur-Pixel) — companion synthetic dataset (arXiv:2606.23144)
- [**Koshur Diacritizer**](https://github.com/Faizaniqbal52/Koshur-Diacritizer) — diacritic restoration (arXiv:2606.15883)
- [**KoshurAI**](https://github.com/Faizaniqbal52/KoshurAI) — KS↔EN neural machine translation

## Citation

```bibtex
@misc{iqbal2026koshurocr,
  author       = {Iqbal, Faizan},
  title        = {KoshurOCR: A Multi-Generation OCR Research Program for Kashmiri Nastaliq},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/Faizaniqbal52/KoshurOCR}}
}
```

## Contact

- **Author:** Faizan Iqbal · [herewithfaizan.in](https://herewithfaizan.in) · [ifaizan041@gmail.com](mailto:ifaizan041@gmail.com)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
