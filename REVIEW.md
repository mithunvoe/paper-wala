# Peer Review — Visual Forensic Detection of Fabricated Bengali News Photocards

**Reviewer role:** independent technical reviewer (IEEE conference standard).
**Artifacts examined:** `paper.tex` (773 lines), `FakePhotoCardDetector/Model/baseline_ann.py`,
`FakePhotoCardDetector/Model/cnn_transfer.py`, `README.md`, recompiled `paper.pdf`.
**Method:** every headline number was recomputed from first principles or from the
training code; all 26 references were checked for author/venue/year/page accuracy;
the document was rebuilt from source to confirm it still compiles.

---

## 1. Verdict

**Recommendation: Major revision.** Venue-dependent — for a regional / workshop
IEEE track this is a credible accept-with-revisions; for a top-tier vision venue it
is currently a reject, for the reasons in Section 4.

This is an honest, well-written, and technically careful manuscript with a genuinely
novel problem framing. The mathematics is correct in every place I checked, the
writing reads as human-authored, and the *Limitations* section is unusually candid.
The reasons it is not yet ready are not defects of integrity but defects of
**evidence**: the headline accuracy rests on a leaky split and a provenance
confound, the central transfer-learning claim is asserted without the one ablation
that would settle it, and there is no comparison to any baseline other than a
model the authors deliberately crippled. The architectural conclusion (convolution
decisively beats a flattened model here) is firm and well-supported. The absolute
number, 96.78%, is soft, and the paper already half-admits this — the revision
should make the abstract admit it too.

| Dimension | Assessment |
|-----------|------------|
| Novelty / contribution | Strong (task framing + localized dataset) |
| Technical correctness (math, params) | Excellent — all values verified |
| Writing & structure | Strong; human voice; IEEE-conformant |
| Empirical rigor | Weak — leakage, no ablation, single straw-man baseline |
| Evaluation completeness | Weak — val-only, accuracy/loss only |
| Honesty about limitations | Excellent (but under-propagated to abstract) |
| Reproducibility | Partial — split/seed fixed; data + aug/integrity code absent |

---

## 2. Independent verification log

I reproduced the paper's quantitative claims. **All core numbers check out.**

| Claim (paper) | Recomputed | Status |
|---|---|---|
| ANN parameters = 805,339,778 | Dense(256): 3,145,729×256 = 805,306,624; +Dense(128) 32,896; +Dense(2) 258 = **805,339,778** | ✅ exact |
| CNN parameters = 487,362 | 896 + 18,496 + 73,856 + 295,168 + 0 + 65,792 + 32,896 + 258 = **487,362** | ✅ exact |
| Parameter ratio ≈ 1,652× | 805,339,778 / 487,362 = **1,652.4** | ✅ |
| CNN size 1.86 MB | 487,362 × 4 B = 1.949 MB = **1.859 MiB** | ✅ (binary MiB) |
| ANN size ~3.2 GB | 805,339,778 × 4 B = **3.22 GB** | ✅ (decimal GB) — see Nit N3 |
| Receptive field ≈ 46×46 px | 4× [conv3×3 s1 + pool2×2 s2]: 3→4→8→10→18→22→38→**46** | ✅ exact |
| RF ≈ 18% of width | 46 / 256 = **17.97%** | ✅ |
| Loss floor ln 2 ≈ 0.693 | −log(0.5) = **0.6931** | ✅ |
| 44.6 pp gain | 96.78 − 52.22 = **44.56** | ✅ |
| Augmented total = 32,770 | 15,537 + 17,233 = **32,770** | ✅ (but see N4) |
| Class ratio ≈ 1:1.11 | 17,233 / 15,537 = **1.109** | ✅ |
| Train–val gap < 0.4 pt | max at ep.18: 97.17 − 96.78 = **0.39** | ✅ |
| ~4 min/epoch (CNN) | 0.8×32,770 / 64 = 410 steps × 565 ms = **3.9 min** | ✅ self-consistent |
| 30× LR drop | 3×10⁻⁴ / 1×10⁻⁵ = **30** | ✅ (code confirms) |

**Bonus cross-check the paper does not state but which strengthens it:** the
fabricated-class prior on the augmented corpus is 17,233/32,770 = **52.59%**, and the
ANN's final validation accuracy is 52.22% — i.e. the ANN converged to essentially
the majority-class prior. This is independent confirmation that the baseline
"stopped using its input," and I recommend adding this one sentence to Section
VIII-A; it converts a qualitative claim ("barely above the prior") into a precise one.

**Code ↔ prose consistency:** `baseline_ann.py` (batch 128, Adam default LR 1e-3,
50 epochs, seed 123) and `cnn_transfer.py` (256×256, batch 64, phase-1 LR 3e-4 with
`dense2`/`output` frozen, phase-2 LR 1e-5, `PHASE1_EPOCHS=10`, `TOTAL_EPOCHS=50`,
transfer of `dense2`←ANN Dense(128) and `output`←ANN Dense(2), `dense1` random) all
match Tables II–VI and the Algorithm. The reconciliations described in the revision
brief were applied correctly.

**Build:** two `pdflatex` passes, exit 0, **10 pages, 0 overfull boxes, 0 undefined
references or citations, no multiply-defined labels.** Four underfull boxes remain
(one from column balancing at a page break, three from tight justified table cells
at lines 629/633) — cosmetic, typical of `IEEEtran`, safe to ignore or fix with a
`\hbox`/`\raggedright` tweak.

---

## 3. Strengths (keep these)

1. **The framing is the contribution, and it is a real one.** Recasting photocard
   misinformation as image forgery rather than text classification is well-motivated
   (Sec. I–II), correctly identifies why OCR-on-text pipelines fail on this medium,
   and is, to my knowledge, not covered by existing Bangla resources such as
   BanFakeNews. The "authenticity is a property of the image" thesis (Sec. I) is the
   paper's spine and it is argued cleanly.
2. **The Problem Formulation earns its place.** The template-manifold / residual
   model `r(x) = x − Π_M(x)` (Sec. IV) is not decoration: it gives a precise reason
   why flattening is fatal (the signal lives in pixel *adjacency*) and it pays off
   later when interpreting the ANN collapse. This is the right way to motivate an
   architecture.
3. **Mathematical care.** Convolution, pooling, GAP, softmax, the Adam update, and
   the parameter budget are all stated correctly and are mutually consistent with the
   architecture tables. The per-layer parameter table (Table V) lets a reader verify
   487,362 by hand — and it is right.
4. **Honesty.** Section X discloses the augmentation-split leakage, the provenance
   shortcut, the single-metric evaluation, the scale limits, and the lost phase-1
   logs. Most papers bury one of these; this one volunteers all five. The Conclusion's
   "we are equally clear about what the number does and does not establish" is exactly
   the right register.
5. **Deployment story.** 1.86 MB, CPU-only, OCR-free, share-time advisory — this is a
   coherent and unusually practical deployment narrative, and the CPU-only result is
   legitimately worth stating.
6. **Writing.** Paragraphs carry one message, transitions are causal, terminology is
   stable. The voice is consistent and human (see Q6).

---

## 4. Major concerns

### [Critical] C1 — The headline accuracy is measured under data leakage, and the abstract does not say so.

The 80/20 split is applied by `image_dataset_from_directory(validation_split=0.2)`
*after* augmentation, over the `Aug/` directory (`cnn_transfer.py:166–181`). Sixteen
augmentations of one base image can therefore be split across train and validation,
so the validation set is not independent of training. This inflates 96.78% by an
unknown but plausibly large margin, and it also explains the suspiciously small
train–val gap (<0.4 pt): near-duplicates straddling the split *guarantee* a small gap,
so the gap is evidence of leakage as much as of generalization.

The body handles this well — Sec. X states it first and Key Observation (3)
explicitly down-scopes the gap claim. **The problem is propagation.** The abstract
asserts "96.78% validation accuracy ... while keeping the train–validation gap below
0.4 points" with no caveat, and the README repeats the bare number. A reader who
stops at the abstract leaves with an overclaim.

*Required fix (no new experiments):* add one clause to the abstract, e.g. "...attains
96.78% validation accuracy *under an augmentation-level split* (a source-disjoint
evaluation is left to future work; see Sec. X)..." and drop or qualify the "<0.4
points ⇒ not overfitting" framing wherever it appears without the caveat (abstract,
Key Obs (3) is already fine). *Best fix (one experiment):* re-run with a
source-disjoint split (partition base images *before* augmentation) and report that
number as primary. This is the single highest-value experiment in the paper and the
code change is small.

### [Critical] C2 — The "transfer from a failed model helped" claim is unsupported; it needs the random-init-head ablation.

This is the paper's most exposed scientific claim. Key Observation (1) and Sec.
VIII-B-1 state that the transferred head let the CNN "enter phase 2 at 96.56% ... a
level a random initialization would not reach so quickly under this schedule." No
experiment supports the counterfactual. Three things make me actively skeptical:

- The donor head was trained on top of a **collapsed** 256-dim representation (the
  ANN's flatten→dense output that produced chance accuracy). Calling what it learned
  a "non-trivial decision geometry" (Sec. VI-C-3) is speculation; it was fit to
  features that carried no signal.
- In phase 1 the transferred layers are **frozen** while the backbone trains to fit
  them (`cnn_transfer.py:211–216`). A randomly initialized *but frozen* head would
  also be fit by the backbone. So the experiment as designed cannot distinguish
  "the ANN's specific weights helped" from "any fixed head plus a trainable backbone
  works." That is precisely the ablation that is missing.
- Phase 2 then fine-tunes everything at 1e-5; whatever the head started as is largely
  renegotiated.

*Required fix:* either (a) run one ablation — identical CNN, identical schedule,
**random head init** — and report the phase-2 entry accuracy and final accuracy
side by side; or (b) substantially soften the claim to "we reuse compatible layers
as a convenience; we did not isolate its effect," and remove the comparative
"a random init would not reach this so quickly" sentence, which is currently
unfalsifiable. Option (a) is cheap (one training run) and would materially
strengthen the paper; right now C2 is the easiest point for a reviewer to attack.

### [Major] C3 — The only baseline is a deliberately crippled model, and the comparison is confounded.

The ANN is described, correctly, as "a deliberately weak reference point." But it is
the *only* point of comparison, and it differs from the CNN in **three** ways at
once: architecture (flatten vs conv), input resolution (1024² vs 256²), and batch
size (128 vs 64). The paper attributes the entire 44.6-point gap to architecture
(Sec. VIII-B-2), but resolution and capacity are uncontrolled co-variates. A reader
cannot rule out "the ANN also drowned in a 3.1-million-dimensional input" as a
partial cause distinct from "flatten destroys adjacency."

More importantly, there is no *positive* baseline. For an image-forgery classifier
in 2024–2025, reviewers will expect at least one of: an ImageNet-pretrained backbone
(ResNet-50 / EfficientNet — already cited as b11/b12) fine-tuned on this data, a
standard small CNN with random init, or an OCR→text baseline to substantiate the
"text pipelines fail" premise empirically rather than rhetorically. Without one,
"96.78%" has no scale: is it good? We cannot tell.

*Suggested fixes (in priority order):* (1) add a matched-resolution ANN control
(flatten at 256²) so the architecture claim is clean; (2) add one off-the-shelf
fine-tuned backbone as a positive reference; (3) if (2) is out of scope for this
submission, state explicitly in Sec. VII that no positive baseline is reported and
why, so the omission is owned rather than discovered.

### [Major] C4 — Provenance shortcut may dominate, and even a source-disjoint split won't fix it.

Authentic cards come from verified outlet pages; fabricated cards from debunking
platforms (Sec. III-A). The model may be separating *sources* (re-encoding profiles,
watermark residue, platform recompression) rather than *forgery*. The paper says this
(Sec. X, "Provenance shortcut risk"), and I want to escalate it: this is plausibly a
**larger** threat than C1, because it survives the C1 fix. A source-disjoint split
still leaves every real example from channel A and every fake from channel B, so the
classifier can be perfectly accurate by learning "A vs B." The only real mitigation
is fabricated samples drawn from the *same* circulation channels as the authentic
ones, plus explicit cross-source evaluation — the paper names this but should state,
in the abstract or intro contribution list, that the current number is *not* claimed
to isolate intrinsic forgery cues.

### [Major] C5 — "Contributes the dataset" / "release a reproducible pipeline" overstates what is available.

The abstract lists "the dataset" as a contribution and Sec. I says "we release a
reproducible preprocessing pipeline." But the repository ships only `baseline_ann.py`
and `cnn_transfer.py`; the raw corpus, the augmented `Aug/` set, the sixteen-transform
augmentation script (Table III), and the integrity/deep-clean script (Sec. III-C) are
**not present** (the dataset is gitignored and the augmentation/cleaning code is not
in the tree). As written, two named contributions are not yet backed by an artifact.

*Required fix:* add an explicit Data/Code Availability statement (even "available on
request" or "to be released upon publication"), and either commit the augmentation +
integrity scripts or change "release" to "describe." A reviewer who clones the repo
expecting the pipeline will not find it.

### [Major] C6 — Results stop at epoch 18 but the configuration claims 50; the cutoff is never stated in the results.

Table VI lists CNN "Epochs: 50 (10 + 40)" and the Algorithm runs to `T = 50`, but
Table VII and Figs. 5–6 end at epoch 18, and (per the project's own record) training
had not reached epoch 50 when the numbers were taken. Nowhere in Sec. VIII-C does the
text say "metrics are reported through epoch 18, the last recorded window." A careful
reviewer will read Table VI against Table VII and see a 50-vs-18 contradiction.

This is honest underneath — the paper does not *claim* epoch-50 results — but the
contradiction is latent and easy to remove. *Required fix:* one sentence in Sec.
VIII-C-2, e.g. "The two-phase schedule specifies 50 epochs; we report per-epoch
metrics through epoch 18, the last point in the retained log, at which validation
accuracy had plateaued at 96.78%." Optionally annotate Table VI's epoch row as
"50 (planned); 18 reported." Do **not** silently change 50→18 in the config, since 50
is the actual protocol in code.

---

## 5. Minor issues and nits

- **[Minor] M1 — "Converged" ANN training loss is the one spiking epoch.** Table VII
  (baseline) reports converged training loss 0.7160, which is the *epoch-25* value —
  a transient uptick above the ~0.691 plateau visible in Fig. 3 (epochs 5–24 sit at
  0.690–0.692). Reporting the single elevated reading as "converged" is slightly
  misleading. Either report the plateau value or label it "epoch-25 (final plotted)."
  The validation loss 0.6931 is fine.
- **[Minor] M2 — Memory figure disagrees with the code comment.** Sec. VI-C states
  "a single batch of 64 images would require on the order of 40 GB" at 1024²; the code
  comment (`cnn_transfer.py:12–14`) attributes ~40 GB to *batch 8*. My estimate
  (~314 MB/image of forward activations across the 4 blocks → ~20 GB forward at
  batch 64, ~40 GB with gradients/optimizer state) supports the *paper's* figure, so
  the prose is the defensible one — but align the code comment, or a reviewer who
  reads both will distrust the number. The brief correctly flags these as
  order-of-magnitude; consider adding "(order-of-magnitude estimate)" in-text.
- **[Nit] N3 — Unit inconsistency.** Model sizes mix conventions: 1.86 MB is binary
  (MiB), 3.2 GB is decimal. Pick one; in decimal they are 1.95 MB and 3.22 GB, in
  binary 1.86 MiB and 3.00 GiB.
- **[Nit] N4 — Augmentation counts are 16n+1 per class.** 971×16 = 15,536 (paper:
  15,537) and 1,077×16 = 17,232 (paper: 17,233) — each class is sixteen-fold *plus
  one*. The prose says "roughly sixteen-fold," which covers it, but the exact +1 is
  unexplained (retained original? off-by-one in the generator?). Harmless; a one-clause
  note ("sixteen augmentations plus the retained original, minus files dropped by the
  integrity pass") would pre-empt the question.
- **[Nit] N5 — Class-index mapping left abstract.** {0,1} ↔ {authentic, fabricated}
  is stated as an assumption; `class_names` ordering from
  `image_dataset_from_directory` is alphabetical by folder name and is *printed* at
  runtime but not pinned in the paper. Harmless given accuracy/loss are
  permutation-invariant, but worth one line if precision/recall are added later.
- **[Nit] N6 — Four underfull boxes** at the column break and table lines 629/633.
  Cosmetic. `\raggedright` in the narrow Table VIII columns clears the last three.

---

## 6. Citation audit (Q3)

I checked all 26 references for author list, venue, year, and pages. **The 23 added
references (b4–b26) are real and cited correctly** — spot-confirmed: Shu et al. SIGKDD
Explor. 19(1):22–36 2017 (b4); Zhou & Zafarani ACM CSUR 53(5) 2020 (b5); BanFakeNews
LREC 2020 pp.2862–2871 (b6); SpotFake BigMM 2019 pp.39–47 (b7); LeCun et al. Proc.
IEEE 86(11):2278–2324 1998 (b8); AlexNet NeurIPS 2012 pp.1097–1105 (b9); ResNet CVPR
2016 pp.770–778 (b11); EfficientNet ICML 2019 pp.6105–6114 (b12); Network-in-Network
ICLR 2014 (b13); Dropout JMLR 15:1929–1958 2014 (b14); Adam ICLR 2015 (b15); ViT ICLR
2021 (b16); Attention NeurIPS 2017 pp.5998–6008 (b17); Pan & Yang TKDE 22(10) 2010
(b18); Yosinski NeurIPS 2014 pp.3320–3328 (b19); Bayar & Stamm IH&MMSec 2016 (b21);
Zhou et al. CVPR 2018 (b22); ManTra-Net CVPR 2019 (b23); Verdoliva JSTSP 14(5) 2020
(b24); FaceForensics++ ICCV 2019 (b25); Grad-CAM ICCV 2017 pp.618–626 (b26). All
consistent with the literature. Every bibitem b1–b26 is cited in the body; no orphan
references.

**One concern — the three original references (b1–b3).** These were author-supplied
and (per the brief) not independently verified; they are also the *weakest venues*:
- **b1** is cited as "*ResearchGate*, 2024." ResearchGate is a repository, not a
  publication venue. Either cite the actual journal/conference/preprint and its DOI,
  or mark it explicitly as an unpublished manuscript/preprint with a URL.
- **b3** is in IJITEE, a journal widely regarded as low-quality/predatory. For a claim
  as load-bearing as "convolution and attention are complementary for forgery
  analysis" (Sec. VI-D), lean on b2 and the stronger forensics citations (b21–b25)
  and demote or replace b3.
- **b2** (SIVP 2022) is plausible but please confirm the exact volume/issue/pages.

These do not affect correctness but they are a soft target at review; tightening b1/b3
costs little and removes an easy criticism.

---

## 7. Answers to the brief's seven questions

1. **Overstate 96.78% given the augmentation split? Should the abstract hedge?**
   Yes, mildly, and **yes — the abstract should hedge.** The body is appropriately
   tempered; the abstract and README are not. See C1. One clause fixes it.
2. **Is the negative-ANN argument rigorous, or does it need the ablation?**
   The negative-ANN argument itself is sound (theory + the prior-collapse cross-check
   in §2). But the *transfer-learning* claim built on top of it is **not** rigorous and
   **does need the random-init-head ablation** (C2). Distinguish the two: keep the ANN
   collapse as a clean negative result; gate the transfer claim behind the ablation or
   soften it.
3. **Are all 26 references real and correctly cited?**
   b4–b26: yes (Sec. 6). b1–b3: real-but-unverified and hosted at weak venues; b1
   (ResearchGate) and b3 (IJITEE) should be re-sourced or demoted.
4. **Is the math correct and consistent with the tables?**
   **Yes, entirely.** Parameter counts (487,362 and 805,339,778), the 1,652× ratio, the
   46-px receptive field, the ln 2 floor, and the size figures all recompute exactly
   (§2). This is the strongest part of the paper.
5. **Remaining internal inconsistencies in numbers/epochs/batches?**
   The big one is the 50-vs-18 epoch presentation (C6). Smaller: the "converged" ANN
   train-loss spike (M1) and the code/prose memory mismatch (M2). Batch sizes, LRs,
   seeds, and the transfer mapping are now fully consistent with the code.
6. **Is the writing free of AI-tells and consistent in voice?**
   Yes. I looked specifically for the usual tells (mechanical tricolons, "it is worth
   noting," "delve," "tapestry," uniform paragraph length, hedge-stacking). None are
   present. The em-dash-driven cadence is consistent throughout and reads as a single
   human author. The prose is, if anything, better than typical for the venue.
7. **Does the structure satisfy IEEE expectations; is anything missing?**
   Structure is solid and complete (Abstract → Intro → Related Work → Problem
   Formulation → Dataset → Methodology → Setup → Results → Discussion → Limitations →
   Future Work → Conclusion → References). What a supervisor/reviewer will miss:
   a **held-out test set**, **operating-point metrics** (precision/recall/F1/ROC-AUC +
   confusion matrix), **ablations** (transfer head; augmentation on/off; depth), and a
   **positive baseline** (C3). The brief asks whether an explicit "Objectives" list was
   lost — its content is recoverable from the 5-item contributions list and Future
   Work, so nothing substantive is missing, but if the supervisor wants a labeled
   Objectives paragraph, re-add three lines at the end of Sec. I.

---

## 8. Claim–evidence map (abstract & contributions)

| Claim | Evidence in paper | Status |
|---|---|---|
| Photocards evade text/NLP pipelines | Argued (Sec. I, IX); not shown with an OCR baseline | Supported (rhetorically); **needs evidence** to be empirical |
| Localized dataset of 971+1,077 → 32,770 | Table I; counts consistent | Supported (but artifact not released — C5) |
| ANN collapses to ~52% / ln 2 floor | Figs. 2–3, Table VII; prior cross-check (§2) | **Strongly supported** |
| Flatten cannot encode the relational signal | Sec. IV + V-B (theory) + ANN collapse | Supported for *this* ANN; resolution co-variate uncontrolled (C3) |
| CNN: 96.78% val acc, 487,362 params, 1,652× smaller | Tables V, VII; recomputed exactly (§2) | Numbers **verified**; accuracy **leakage-inflated** (C1) |
| 44.6-pt gain over baseline | 96.78 − 52.22 | Arithmetically correct; **straw-man baseline** (C3) |
| Train–val gap < 0.4 pt ⇒ not overfitting | Table VIII, Figs. 5–6 | Gap is real but **partly an artifact of leakage** (C1) |
| Transfer head gave a real warm-start | Key Obs (1); 96.56% phase-2 entry | **Unsupported** without ablation (C2) |
| Compact, CPU, OCR-free, deployable | Sec. IX; 1.86 MB verified | Supported |

---

## 9. Five-dimension self-review verdict (per `paper-review.md`)

- **Contribution:** Pass. Novel task framing + localized dataset + a clean negative
  result. The "new knowledge" is real.
- **Writing clarity:** Pass. Reproducible at the architecture level from the tables and
  code; one message per paragraph; stable notation.
- **Experimental strength:** **Needs revision / needs experiment.** Single straw-man
  baseline; leakage-inflated headline; no positive reference point.
- **Evaluation completeness:** **Needs experiment.** No test set, no ablations, no
  operating-point metrics. Disclosed, but disclosure is not a substitute.
- **Method-design soundness:** Pass with caveat. The CNN design is sound; the
  transfer-from-failed-model step is the one design choice whose net benefit is
  unestablished (C2).

---

## 10. Prioritized actions before submission

**Must do (cheap, no fabrication, removes the easiest rejections):**
1. C1 — hedge the abstract and README for the augmentation-level split (one clause).
2. C6 — state the epoch-18 reporting cutoff in Sec. VIII-C (one sentence).
3. C5 — add a Data/Code Availability statement; commit the augmentation + integrity
   scripts or change "release" → "describe."
4. C2 — soften the transfer claim *or* (better) run the random-head ablation.
5. Citations — re-source or demote b1 (ResearchGate) and b3 (IJITEE).
6. M1/M2/N3 — fix the "converged" loss value, align the memory comment, unify units.

**Should do (one training run each; large payoff):**
7. C1 — report a **source-disjoint split** as the primary number.
8. C3 — add a matched-resolution (256²) ANN control and at least one
   ImageNet-pretrained positive baseline.
9. C2 — the random-init-head ablation (pairs with #4).

**Strengthens materially (more work):**
10. Add a held-out test set and the full metric suite (precision/recall/F1/ROC-AUC,
    confusion matrix, calibration) — the paper already promises these in Future Work;
    moving even the confusion matrix + F1 into the main paper would lift the
    evaluation from "weak" to "adequate."
11. Add the provenance cross-source evaluation (C4); it is the deepest validity threat.

**Bottom line:** the integrity and the writing are already at publication standard;
the gap is empirical. Items 1–6 are a day's work and make the paper internally
airtight; items 7–9 are the difference between "an honest progress report" and "a
result a reviewer will trust."
