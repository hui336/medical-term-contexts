# Finding 哮喘 and asthma in web text

In the Chinese and English samples from [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX), I tracked which part of each sentence the encoder should read as the target. Each row below describes one retained context. The two languages were sampled separately, so the rows have no translation pairing.

| Search term | Documents sampled | Documents represented in the retained contexts | Retained contexts |
| --- | ---: | ---: | ---: |
| 哮喘 | 48,000 | 76 | 124 |
| asthma | 48,000 | 128 | 378 |

## Six matches from two documents

All offsets refer to the full text segment before encoding. They use Python's `text[start:end]` convention, starting at zero and excluding the end position. Lengths are in characters.

| Language | Context | Length | Retained span |
| --- | --- | ---: | --- |
| Chinese | Allergic asthma as a public health issue | 24 | `[3:5]` |
| Chinese | A comparison of asthma rates in adults and children | 36 | `[8:10]` |
| Chinese | A research lecture on allergic asthma | 52 | `[14:16]` |
| English | “incident **asthma** in older children” | 107 | `[23:29]` |
| English | “**asthma** onset in subjects without asthma” | 141 | `[60:66]` |
| English | “occupational **asthma** related to working in mouldy buildings” | 82 | `[37:43]` |

The Chinese rows summarize a university lecture announcement archived from `xinwen.hrbcu.edu.cn`. The English rows quote short fragments of a journal review, including a section heading in the last row. These examples illustrate how the matcher works. One document can contribute many contexts.

## Why keep the offsets?

In the fifth row the same word occurs twice. The [matcher](../term_contexts/matching.py) returns both spans. The [extraction step](../term_contexts/pipeline.py) keeps the first valid mention of a given name within a sentence, so the encoder uses `[60:66]` only.

After [installing the package](../README.md#run-the-code-sample), try the matching step on the fragment above. Its first character is at position 60 in the full sentence.

```python
from term_contexts import Matcher

fragment = "asthma onset in subjects without asthma"
matches = Matcher("en", ["asthma"]).find(fragment)
print([(60 + m.start, 60 + m.end) for m in matches])
# [(60, 66), (93, 99)]
```

The [runnable scoring example](../README.md#follow-one-pair-through-the-code) uses separate, hand-written sentences.

English excerpts from [Caillaud et al. (2018), *European Respiratory Review*, 27, 170137](https://doi.org/10.1183/16000617.0137-2017), © ERS 2018, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Excerpts are shortened and emphasis is added. The license applies to the quoted text.
