# Source revisions and access limits

You need **none** of these downloads for `make verify`, `make example`, `make controls` or `make states`. This inventory identifies original inputs. It does not grant access, authorize reuse or establish that a mirror has permission to redistribute the underlying works. The paper and its bibliography give the research citations. Review current terms with the source provider before obtaining material. No raw text, judgments, case-level observations, vectors, downloaded code archives or weights are bundled.

## Data

The revisions below identify Hugging Face repositories, not local working copies or split assignments. The source cards and primary notices were reviewed on 16 December 2026 for this study. Historical article selection, family assignments, prepared query order, admitted population and case exclusions require additional records. Do not recover a training split by concatenating whatever files happen to be available.

| Source and role | Repository and revision | Access considerations |
|---|---|---|
| MLDR English: training and full-catalog development evaluation | `Shitao/MLDR` at `d67138e705d963e346253a80e59676ddb418810a` | The card says MIT. The underlying Wikipedia articles have their own rights and attribution obligations. The questions were generated, not drawn from search logs. No official test scores are reported. |
| FiQA: financial questions and answers for training | `BeIR/fiqa` at `979c07a7cb5ccc6ca009792241fa1250b98055dd`; `BeIR/fiqa-qrels` at `252958f2d646e22cab6d0c72dd3f0d5de6d0655a` | The primary task page limits training data to non-commercial use. Do not rely on the BEIR card's CC BY-SA 4.0 label to set that restriction aside. |
| NarrativeQA: derived question-to-story retrieval | `deepmind/narrativeqa` at `2e643e7363944af1c33a652d1c87320d0871c4e4` | Apache 2.0 metadata do not authorize reuse of the stories. Review individual books and scripts separately. |
| MS MARCO QA v2.1: admitted TRAIN subset, not the document ranking collection | `microsoft/ms_marco` at `a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a` | Microsoft states non-commercial research purposes only and does not extend an intellectual property license. Check the original access agreement, not only the mirror. |
| Natural Questions: admitted TRAIN subset | `google-research-datasets/natural_questions` at `e8103d566bef4154c2c12b17c6095ec5275840cc` | The card lists CC BY-SA 3.0. Review attribution and Wikipedia source obligations separately. |
| ECtHR-PCR: date-restricted citation retrieval | `RashidHaddad/ECTHR-PCR` at `8062cc93b20c50cd3fa17e6dd7cf2e81baa187e7` | We found no dataset license in the pinned README. Court source: **© ECHR-CEDH**. Judgments can contain names and sensitive facts. No case records or identifying examples are included. |

The European Court of Human Rights permits free reproduction of its texts with attribution for private use or for information and education connected to its activities. Other uses require prior written permission. This is not a blanket license for a third-party dataset, model, or public distribution. A separately authorized analysis must also address privacy, data protection, retention and processing location.

Primary notices: <https://sites.google.com/view/fiqa/home> · <https://microsoft.github.io/msmarco/> · <https://www.echr.coe.int/en/copyright-and-disclaimer> · <https://github.com/google-deepmind/narrativeqa>. Locate a pinned dataset at `https://huggingface.co/datasets/NAME/tree/REVISION` using the table above. A revision is not a right to access a restricted split.

## Encoders and comparator

| Component | Origin | Scope |
|---|---|---|
| GTE-ModernBERT-base | `Alibaba-NLP/gte-modernbert-base` at `e7f32e3c00f91d699e8c43b53106206bcc72bb22` (Apache 2.0 card) | `artifact/encode_documents.py` checks five local files by digest and does not download them. It does not recreate the original feature cache. |
| E5-large-v2 | `intfloat/e5-large-v2` at `f169b11e22de13617baa190a028a32f3493550b6` (MIT card) | Historical released and adapted comparisons. The model revision alone does not identify a fine-tuned endpoint. |
| REIGN-style control | <https://github.com/devrimcavusoglu/reign/tree/af6730e56be0113ba6a6337307bd66933e1a4e1f> (Apache 2.0) | The study uses an adaptation with matched frozen inputs and supervision. It is not a reproduction of released REIGN checkpoint scores. Review source, modification and notice obligations before distribution. |

Model cards: <https://huggingface.co/Alibaba-NLP/gte-modernbert-base> · <https://huggingface.co/intfloat/e5-large-v2>. TeX class, bibliography style, fonts and other external dependencies must be obtained separately. In the full experiment package, `README.md` describes the build and `docs/inputs.md` lists the input formats.

The full package's review register (`docs/rights.tsv`) covers the proposed files, not these external inputs. No software license or public rights decision for this package is implied by any upstream label.
