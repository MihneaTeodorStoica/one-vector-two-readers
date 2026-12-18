# One Vector, Two Readers

**Predictive Fit and Retrieval Utility in Long Documents**  
[Mihnea-Teodor Stoica](https://orcid.org/0009-0005-2173-6580) · Preprint · December 2026

[Paper](paper/preprint.pdf) · [Supplement](paper/supplement.pdf) · [Paper source](paper/main.tex) · [Flat journal source archive](paper/article-source.zip) · [Supplement source](paper/supplement.tex) · [Experiments](experiments/README.md) · [Build both PDFs](#rebuild-the-displays-and-pdfs) · [Evidence](docs/evidence.md) · [Citation](CITATION.cff)

Can a search engine keep one vector per document without giving up the benefit of splitting long texts? An inner product with the **unnormalized mean of two unit segment vectors** gives the mean of their two scores. Storing that mean in one row preserved nDCG@10 for every query in both development sets, though some ranks changed. Taking the maximum instead helped on English questions and hurt on legal cases.

Prediction loss alone did not identify the better reader. On 350 long English MLDR documents, two decoders had nearly identical average prediction loss. When asked to match two missing chunks to their positions on fresh 64-chunk windows, they scored **60% and 85%**. Copying the nearest visible chunk scored **91%**. A tie earns half credit. The main transfer comparison uses one training seed; these are not held-out test results.

## Reproduce one comparison

Should a single strong passage outweigh two moderate matches? Keep the stored segments fixed and change only the scoring rule.

Run these commands from the repository root on Linux with GNU Make, CPython 3.12 and NumPy 2.2.6. These checks need neither PyTorch nor a download of model weights or benchmark data. See [CPU setup](#start-without-the-original-datasets) for the full training examples.

```sh
make reproduce # replay the exploratory three-reader comparisons
make readout   # try three scoring rules on a small constructed example
OPENBLAS_NUM_THREADS=1 python3 -IB artifact/state_readout.py replay \\
  results/readout.json --check paper/readout/readout.tex
make verify    # replay comparisons and validate all registered evidence
```

The first command scores five invented documents. The second checks the [reported table](paper/readout/readout.tex) against the [saved observations](results/readout.json). Look for **X vs. M**: maximum minus mean nDCG@10 was **+0.006472** on English MLDR and **−0.014987** on ECtHR. The joint band includes zero for MLDR, not for ECtHR. [How to read the comparison](docs/evidence.md#what-does-the-maximum-add)

`make reproduce` derives the three-reader contrasts from bundled rank counts and archived means. It does not train models, run search, reproduce confidence intervals or independently authenticate the source rankings. `make verify` also checks file hashes and saved tables. None of these commands reconstructs original rankings from raw text or opens a held-out split. See [the evidence guide](docs/evidence.md#reproduce-the-three-retrieval-comparisons) for scope. The prospective test-set protocol is frozen in [docs/protocol.md](docs/protocol.md); it has not been run.

## From the paper to the code

| Question | Implementation | Run or inspect |
| --- | --- | --- |
| Can the model predict a missing chunk and put it in the right place? | [Masked model](studies/phase2/masked_chunk_model.py) · [Prediction evaluation](artifact/evaluate_prediction.py) | [Prediction and ranking](docs/inputs.md#separate-prediction-quality-from-ranking) |
| Does pretraining help retrieval? | [Pretraining](studies/phase2/masked_chunk_pretrain.py) · [Transfer](studies/phase2/masked_retrieval_transfer.py) · [Paired fit](artifact/run_pair.py) | `make example` · [Seed-17 records](experiments/seed17.json) |
| Can one stored vector replace two? | [Scoring rules](artifact/state_readout.py) · [One-vector index](artifact/packed_reader.py) | `make readout` · [Store the mean](docs/inputs.md#store-the-mean-as-one-vector) |
| Does the comparison depend on fitting a retrieval head? | [Unfitted readers](artifact/unfitted.py) | `make unfitted` · [Saved comparison](paper/unfitted/unfitted.tex) |
| Does combining lexical and dense rankings help? | [Rank fusion](artifact/rank_fusion.py) | `make fusion` · [Paired results](paper/fusion/fusion.tex) |

For your own data, start with [text search](docs/inputs.md#search-your-own-text) or [two ranked lists](docs/inputs.md#fuse-two-saved-rankings). For the original runs, the [experiment inventory](experiments/README.md) records the inputs and commands available for each study. Check [data and model access](docs/sources.md) before obtaining external inputs. The [model definitions](src/onevector/models.py), [objectives](src/onevector/objectives.py) and [evaluation code](src/onevector/evaluate.py) are included.

## What the two tasks tell us

For retrieval, the masked model scored **0.266 nDCG@10** versus **0.311** for a fresh start on 200 development queries and 200,000 candidates. Letting only the other 199 queries choose the checkpoint for each query narrowed the gap from 0.045 to 0.043. Changing the linear reader could reverse the ordering of the frozen encoders, but neither beat simple weighted pooling with the same fitted reader. These are one-seed development results, not a held-out test.

Splitting the document does not require storing both parts at search time. On 1,960 legal development cases, averaging the two segment scores gave **0.153** versus **0.138** for the larger score and **0.142** for the original single vector. On English MLDR the maximum led the mean, but its joint band included zero. Storing the average of the two unit vectors in FP32 gave the same nDCG@10 as averaging scores for every query on both tasks. Some ranks still changed. Use **inner product, not cosine**, to keep this property in exact arithmetic. See the [scoring comparison](docs/evidence.md#what-does-the-maximum-add) and the [one-vector check](docs/evidence.md#one-row-per-document).

The [same directions appeared without fitting retrieval heads](docs/evidence.md#without-fitted-heads). This check reused the development queries and pretrained GTE features. It did not reproduce every rank or isolate the effect of training.

The repository includes 26 saved result files. You can rebuild the tables and figures without the original collections. You cannot retrain the historical models from this checkout alone: it omits raw benchmark text, case records, model weights and feature caches. The [experiment inventory](experiments/README.md) lists the missing inputs for each stage.

## Start without the original datasets

Use GNU Make and CPython 3.12 on Linux. If you only want `make verify`, the only Python package you need is NumPy 2.2.6. To run the experiments and tests or generate the figures, use the [CPU wheel lock](requirements-cpu.lock) on x86-64 Linux with glibc 2.28 or newer. It fixes one SHA-256 per wheel, including transitive dependencies. The [direct requirements](requirements.txt) are a reference for other platforms, not a lock for them.

<details>
<summary>Install the pinned CPU environment, including offline setup</summary>

Set `RUN` to a new scratch directory outside this checkout. Only the download needs network access. It retrieves about 292 MB from PyPI and the official PyTorch CPU wheel page. You can move the `wheels` directory to a matching offline machine and create the virtual environment there instead. Do not copy an installed environment.

```sh
mkdir -p "${RUN:?Set RUN to a new scratch directory}/wheels"
python3.12 -Im venv "$RUN/venv"
export PATH="$RUN/venv/bin:$PATH"
python -Im pip --isolated --disable-pip-version-check --no-cache-dir download \
  --only-binary=:all: --require-hashes --index-url https://pypi.org/simple \
  --find-links https://download.pytorch.org/whl/cpu/torch/ \
  --dest "$RUN/wheels" -r requirements-cpu.lock
```

Install offline, then run the checks from the checkout root with the environment still on `PATH`. The lock covers Python packages, not the interpreter, system tools, TeX cache or model files. The reference setup uses CPython 3.12.14 and pip 25.0.1.

```sh
python -Im pip --isolated --disable-pip-version-check --no-cache-dir install \
  --only-binary=:all: --require-hashes --no-index --find-links "$RUN/wheels" \
  -r requirements-cpu.lock
python -Im pip check
```

</details>

<details>
<summary>Run the 14 CPU examples and the test suite</summary>

```sh
make verify    # check file hashes, replay reported comparisons and regenerate saved tables
make reproduce # replay the exploratory three-reader comparisons
make example   # train two small END models and compare their rankings on constructed vectors
make sampled   # fit a pair with sampled windows and pools; compare selected and final ranks
make controls  # fit four masked predictors and compare five frozen document encoders
make states    # compare seven ways of storing and scoring the same document chunks
make readout   # keep the two stored vectors fixed and change only how they score a document
make judgments # see how a new positive below both top tens can change nDCG
make packed    # write one vector per document, reopen the files and check ranks at two precisions
make search    # build an index, discard the segments and retrieve documents without labels
make unfitted  # compare three rankings on invented blocks without fitting a retrieval model
make fusion    # combine saved rankings and compare paired changes on three invented queries
make resident  # compare four exact search routines on the same invented queries
make citations # rank earlier decisions and test sensitivity to shared citations
make pools     # draw training batches and trace their assumed negatives
make masks     # see when a chunk first becomes a prediction target
make test      # run the portable tests on constructed inputs
```

`make verify` checks the supplied bytes against `SHA256SUMS` and the saved values against the generated tables. It cannot establish where those bytes came from. The fourteen examples use constructed inputs, not the study's data or full schedule. None needs pretrained weights. `make verify`, `make readout`, `make judgments`, `make packed`, `make search`, `make fusion`, `make resident`, `make citations`, `make pools` and `make masks` need only NumPy.

- `make example` compares the final models after fitting on every training document at once.
- `make sampled` connects `make masks` and `make pools` to actual training. It fits two models on identical retrieval batches, then shows how choosing each checkpoint on DEV changes the comparison. Look at `selected` alongside `final`; neither is a held-out result.
- `make controls` tests whether each decoder assigns its predictions to the right locations, then fits simple readers to the unmasked vectors **without** relevance fine-tuning.
- `make states` skips training. It varies the number of segments at fixed precision and the precision at fixed segment count, then compares one FP32 vector with up to two FP16 vectors.
- `make readout` separates a strong match to one segment from agreement across segments. For a five-document example, it compares maximum and mean similarity with a cosine against the average direction. Each rule can pick a different winner.
- `make judgments` starts with **every top-ten hit already judged**. One extra positive outside both lists shrinks the first query's nDCG gap. Across two queries that alone can reverse the lead. Inspect `reversal` or [try your own lists](docs/inputs.md#stress-test-the-judgments).
- `make packed` uses the five documents from `make readout` to compare precomputed means and single roots. Inspect `storage` for file and resident bytes, then `contrasts` for score, ranking and relevance changes. The example uses temporary files.
- `make search` uses only the segment vectors and catalog to build one index. It then searches with three new query records, without relevance labels or a baseline index. The first query returns B, D, C. See [build and search](docs/inputs.md#search-without-judgments) to use your own vectors.
- `make fusion` shows how two rankings can tie on average even when their first hits differ. To combine your own search outputs without labels, see [Fuse two saved rankings](docs/inputs.md#fuse-two-saved-rankings).
- `make resident` compares a root, a stored mean and two ways to compute the maximum. Inspect `common` for the scores, array sizes and rank agreement. The clock values in this tiny single-process example are not a benchmark. See [how to run four separate passes](docs/inputs.md#time-exact-search) or [read the study aggregates](docs/evidence.md#resident-search).
- `make citations` shows why a reranker cannot rescue a missing precedent. It scores six systems on four invented cases, then removes all families citing each precedent in turn.
- `make pools` builds candidate sets from two sources without training logs. A document added as a positive for one query can count as a negative for another.
- `make masks` draws windows from documents of different lengths. A first prediction can concern a chunk the model has already seen as context.

</details>

### Use your own inputs

**Have text but no labels?** [Build an index and search it](docs/inputs.md#search-your-own-text) with two JSON Lines files and a separately obtained GTE snapshot. The [offline text command](artifact/search_text.py) uses the frozen encoder, not a trained retrieval head. You can issue new queries without the original document file. Keep the digest from your own build: CPU thread counts can change scores and index bytes. For the tested settings, set `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1` in the environment.

**Have judgments but no training set?** [Compare three readers without fitting](docs/inputs.md#compare-three-readers-without-fitting) on your own text or cached blocks. `make unfitted` needs the full CPU environment but no model files. It shows how each rule can put a different document first. If you also have training labels and want to fit a pair of models, use [the training recipe](docs/inputs.md#small-text-collection-encode-fit-score).

### Inspect the saved study results

To inspect the study instead of the examples, start with the supplied counts. A batch has 128 documents, but the median query draw has **25** assumed negatives after masking. The first command recalculates this distribution by source. The second counts distinct evaluation candidates in the training records: all 15,523 shared documents appeared as assumed negatives and 2,606 also as positives. The third checks where the negatives came from. In 37,657 of 320,000 draws, random fill supplied none. These are training roles, not judgments of relevance to the evaluation queries.

```sh
python3 -IB artifact/training_exposure.py replay results/exposure.json
python3 -IB artifact/catalog_contact.py replay results
python3 -IB artifact/draw_pools.py replay results
```

How much of masked pretraining covered new positions? Run `python3 -IB artifact/draw_spans.py replay results/reuse.json`. Of 2,800,000 predictions, 186,218 were the first prediction at that position in that document. **127,036 of those first targets had already appeared as visible context.** The [evidence notes](docs/evidence.md) explain what changed when the windows grew from 16 to 64 chunks.

On the previously examined legal development cases, reranking narrowed the masked model's deficit by **0.007884 nDCG@10** without reversing it. `python3 -IB artifact/precedent_impact.py replay results` checks the paired differences and omission summaries. Recomputing the omissions requires the private citation links.

For a ranking check that needs no vectors, run `python3 -IB artifact/catalog_overlap.py replay results`. It compares the selected lists before and after removing candidates shared with the training pool. At a fixed depth of 500, the K1 reranker’s masked-minus-fresh gap drops from +0.009397 to +0.004745. No judged positive was removed.

Does adding BM25 improve the ranking? The [paired analysis](docs/evidence.md#what-changes-when-a-lexical-list-is-added) separates a change in the order of two E5 models from a gain over BM25 itself. Neither fused list beats BM25 on mean nDCG@10. The count table can reproduce the comparison, not the original search. Of 101 distinct rank patterns, 85 occur only once. The counts omit query IDs and order, but that does not guarantee anonymity.

## Rebuild the displays and PDFs

Edit the [article](paper/main.tex), [supplement](paper/supplement.tex) and [shared bibliography](paper/references.bib) in `paper/`. Build an unmodified checkout first to check the reference output.

`make displays OUT="$RUN/figures-build"` regenerates the TeX table bodies and five vector figures without a TeX installation. For both PDFs, first obtain the build tools on a connected machine. Only the [bootstrap script](artifact/paper_tools.py) and the [file list](artifact/tex-files.tsv) need to be on that machine. Keep them together. Use Python 3.12 with a working system CA bundle.

```sh
RUN=$(mktemp -d)
uv venv --python 3.12 "$RUN/venv"
uv pip install --python "$RUN/venv/bin/python" numpy==2.2.6 matplotlib==3.10.3
. "$RUN/venv/bin/activate"
python -IB artifact/paper_tools.py fetch "$RUN/tex"
```

The bootstrap checks the Linux x86-64 Tectonic 0.17.0 release, [Springer SVJour3 and its bibliography style](https://github.com/DanySK/Template-LaTeX-Springer-svjour3/tree/3203d5a64d9b0971e4656c68a2324d6ead9c3c8c) and the selected files from Tectonic’s `2022.0r0` archive. The server must honor byte ranges. If a length, position or digest differs, stop rather than substituting a newer class or a different font. Fetch into a new directory. No manuscript or data is uploaded.

Move the complete `tex` directory, preserving the executable bit, to the offline machine if necessary. Activate the Python environment above. Choose a **new output directory** each time. The build rechecks the tools, regenerates the displays and uses a local bundle and a new cache.

```sh
make paper OUT="$RUN/paper-build" TEXTOOLS="$RUN/tex"
```

The build follows the [Journal of Intelligent Information Systems author instructions](https://link.springer.com/journal/10844/submission-guidelines). Under `$RUN/paper-build/pdf/` it produces:

- `main.pdf`: the compiled `smallcondensed` manuscript. The journal's 25-page limit includes references, figures and tables.
- `article-source.zip`: the flat LaTeX source set used to compile `main.pdf`, with editable tables, bibliography, Springer files and five numbered vector figures. The source files are also in `$RUN/paper-build/article/`.
- `ESM_1.pdf`: Online Resource 1, for separate upload as supplementary material. The [supplement source](paper/supplement.tex) stays outside the article archive.

Compare text and rendered pages, not just PDF hashes: metadata can differ. At submission, also enter the author contribution, funding and competing interests in the journal interface and review the PDF it compiles.

## What can be reproduced?

- **Included:** aggregate rank counts, display inputs, table and figure generators, controlled tests and the CPU examples above. [Evidence notes](docs/evidence.md) distinguish recomputation from transcription checks.
- **With authorized inputs:** family and query screening, fixed-reader fits, masked prediction, nested shortlist comparisons and date-filtered citation retrieval. See the [source revisions and access limits](docs/sources.md) and [input contracts](docs/inputs.md).
- **Historical experiments:** the [inventory](experiments/README.md) maps the original training and evaluation programs to their claims. Some require author-held runtime components, private selections or missing command records. They are not turnkey launchers. No included command releases a test partition or makes a new run interchangeable with a reported one.

## Citation and reuse

Mihnea-Teodor Stoica (2026). *One Vector, Two Readers: Predictive Fit and Retrieval Utility in Long Documents*. Preprint. [Citation metadata](CITATION.cff).

The [MIT license](LICENSE) covers the author's original contributions, including software, papers, figures and results. The [file register](docs/rights.tsv) identifies each file's role. Third-party material retains its own terms. This license does not grant access to external data, model weights or dependencies. See [sources and access limits](docs/sources.md).

The author verified the [evidence register](docs/evidence.tsv) and references. This preprint has not undergone editorial peer review. The checks here are not independent replication.
