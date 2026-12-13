# Medical terms in Chinese and English

Do **哮喘** and **asthma** appear in similar contexts? Given a pair of medical terms, I compare their usage in separate Chinese and English texts. I measure both how close the two term vectors are and how each term relates to words like *breathing* and *pain*.

My ongoing study uses ICD-11 names, four multilingual models and 48,000 [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX) documents per language. For **哮喘**, I retained **124 contexts from 76 documents**. For **asthma**, I retained **378 contexts from 128 documents**. [See six matches from the study](examples/asthma.md), including a sentence where *asthma* occurs twice.

## Run the code sample

This excerpt runs two comparisons on three [term pairs](examples/terms.csv) and 52 [hand-written sentences](examples/sentences.jsonl). The scores below come from these examples. The study corpus and its alignment scores stay private.

From the repository root with Python 3.10–3.12, run

```bash
python -m pip install .
python -m term_contexts --input examples --output run
```

| Term pair | Direct cosine | Neighborhood correlation |
| --- | ---: | ---: |
| 哮喘 / asthma | 0.445 | 0.736 |
| 肺炎 / pneumonia | 0.587 | 0.395 |
| 高血压 / high blood pressure | 0.683 | 0.498 |

The default run matches and deduplicates mentions, looks up cached DistilBERT vectors by sentence and span, then computes both scores. Open `run/contexts.jsonl` to inspect the matches, `run/embeddings.npz` for the vectors, or compare the two CSVs with the [expected scores](examples/scores.csv) and [neighbor rankings](examples/neighbors.csv).

To recompute the vectors from text or try your own sentences, use a new output directory and run

```bash
python -m pip install ".[encoder]"
python -m term_contexts --input examples --encode --output fresh-run
```

The first run with `--encode` downloads the pinned [multilingual DistilBERT checkpoint](https://huggingface.co/distilbert/distilbert-base-multilingual-cased). The last few digits can vary across devices.

## Follow one pair through the code

| Language | One sentence from the example |
| --- | --- |
| Chinese | 社区中心举办了关于**哮喘**的讲座。 (*The community center held a talk about asthma.*) |
| English | The school updated its **asthma** policy in September. |

The Chinese example on line 1 appears again on line 7. The code keeps it once. On line 3, jieba treats 儿童哮喘 (*childhood asthma*) as a single word, so the boundary check skips the substring 哮喘. That leaves two Chinese contexts and three English ones.

The encoder maps each character span to subword positions and averages their final hidden states to get **one vector per occurrence**. Averaging the occurrence vectors gives **one vector per term in each language**.

### How close are the two vectors?

Taking the cosine between the Chinese and English vectors gives **0.445**. This is the direct cosine baseline.

### Are the two terms close to the same reference words?

The code also builds a vector for each reference concept, such as *pain* or *breathing*, in each language. In Chinese, the four closest references to 哮喘 are the four rows below. The code looks up those very same concepts on the English side.

| Reference concept | Chinese cosine to 哮喘 | English cosine to *asthma* |
| --- | ---: | ---: |
| Pain (疼痛) | 0.611 | 0.542 |
| Breathing (呼吸) | 0.581 | 0.551 |
| Air (空气) | 0.556 | 0.451 |
| Water (水) | 0.476 | 0.417 |

The Pearson correlation between the two columns is **0.885**. Starting from the English side selects a different list (*breathing*, *child*, *pain*, *sleep*) and gives **0.587**. Their average, **0.736**, is the neighborhood score for this pair. See the [complete neighbor table](examples/neighbors.csv) for both directions.

In this small example, asthma ranks third by direct cosine and first by neighborhood correlation. Its two vectors are relatively far apart, yet the reference words show a similar pattern of stronger and weaker associations across languages.

I adapted the bidirectional comparison from [Thompson, Roberts and Lupyan (2020)](https://doi.org/10.1038/s41562-020-0924-8) to use mean contextual vectors. The study draws reference words from NorthEuraLex. The example has seven [reference concepts](examples/anchors.csv) with usable contexts in both languages and takes four neighbors per direction.

## Read the implementation

- [Bilingual matching](term_contexts/matching.py) keeps the original text and character offsets. It checks Chinese word boundaries with jieba and handles English inflections through lemmatization.
- [Context encoding](term_contexts/encoding.py) maps character spans to subword positions and keeps the full span when trimming long inputs.
- [Scoring](term_contexts/pipeline.py) groups mentions by term and language. The [neighborhood code](term_contexts/neighborhood.py) ranks references independently on each side and joins the similarity values by concept ID.
- [Tests](tests/) check span recovery, duplicate handling, cache lookup, and the two directions of neighbor selection. Run `python -m unittest discover -s tests -v`.
