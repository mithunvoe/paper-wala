# Visual Forensic Detection of Fabricated Bengali News Photocards

Research paper and accompanying model code for detecting fabricated Bengali news
*photocards* (single-image graphical news summaries) as a visual image-forgery
problem rather than a text-classification problem.

Localized misinformation in Bangladesh spreads largely through photocards that
imitate the branding of trusted news outlets. Because the misleading payload is
rendered as pixels, conventional text-based fact-checking pipelines never see it.
This project reframes the task as pixel-level forgery detection and benchmarks a
compact convolutional model against a deliberately weak fully connected baseline.

## Headline results

| Model | Input | Parameters | Val. accuracy |
|-------|-------|-----------:|--------------:|
| Baseline ANN (flatten + dense) | 1024x1024 | ~805M | ~52.2% (collapsed to the ln2 floor) |
| CNN with transfer learning | 256x256 | 487,362 | **96.78%** |

The CNN reaches a 44.6 percentage-point gain over the ANN with roughly 1,652x
fewer parameters, trained entirely on CPU. The ANN's near-random performance is
itself a result: it shows empirically that a flattened representation cannot
preserve the spatial correlations forgery detection depends on.

> **Read the headline number with care.** The 96.78% is measured on an
> augmentation-level split (augmented variants of one base image can fall on both
> sides of the train/validation boundary) and the authentic and fabricated classes
> are drawn from different sources. It should be read as an optimistic estimate
> pending a source-disjoint, cross-source evaluation. See *Status and caveats*
> below and the paper's *Limitations and Threats to Validity* section.

## Repository structure

```
paper.tex                          IEEE-conference LaTeX source of the paper
paper.pdf                          Compiled paper (10 pages)
FakePhotoCardDetector/
  Model/
    baseline_ann.py                Fully connected baseline (the negative result)
    cnn_transfer.py                Four-block CNN with two-phase transfer learning
```

The dataset (`Aug/`) and training checkpoints are not committed because of their
size; the scripts regenerate them from the raw corpus.

## Building the paper

The document compiles with a standard TeX Live installation (it uses `IEEEtran`,
`pgfplots`, `subcaption`, `algorithm`, and `algpseudocode`):

```bash
pdflatex paper.tex
pdflatex paper.tex   # second pass resolves cross-references and citations
```

Figure files are optional for compilation. The `\paperfig` macro includes a real
image (`real_sample_1.png`, `fake_sample_1.png`, etc.) when present and otherwise
draws a labelled placeholder, so the document always builds. Drop the four sample
images into the working directory with their referenced base names to replace the
placeholders.

## Training the models

Both scripts expect an augmented dataset under `FakePhotoCardDetector/Aug/` with
one subfolder per class. The ANN is trained first; its epoch-50 checkpoint then
seeds the CNN's classifier head.

```bash
cd FakePhotoCardDetector/Model
python baseline_ann.py      # trains the baseline ANN, checkpoints every 10 epochs
python cnn_transfer.py      # builds the CNN, transfers the compatible head layers,
                            # then runs the two-phase schedule (warm-up + fine-tune)
```

## Status and caveats

This is an active research project. The reported validation accuracy is measured
on an augmentation-level split, and the authentic/fabricated classes come from
different sources; both points are discussed in the paper's
*Limitations and Threats to Validity* section. A source-disjoint, in-the-wild
evaluation and a dual-stream CNN--ViT architecture for layout verification are in
progress.
