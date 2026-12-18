#!/usr/bin/env python3
"""Build an offline NLP article, examples and figures from a fixed manifest."""
from article_bundle import bundle

ARTICLE = "NLP与HuggingFace入门.md"
GITHUB_SOURCE = (
    "https://github.com/LMJian/LMJian.github.io/blob/main/"
    "examples/nlp-huggingface/"
)
SOURCE_FILES = (
    ".gitignore", "README.md", "coverage.md", "review.md",
    "examples/common.py", "examples/bow_baseline.py",
    "examples/tokenize_word2vec.py", "examples/attention_numpy.py",
    "examples/sequence_classifier.py", "examples/translation.py",
    "examples/hf_inspect.py", "examples/datasets_demo.py",
    "examples/hf_finetune.py", "examples/reviews.csv",
    "examples/requirements.txt", "examples/requirements-lock.txt",
)
IMAGE_FILES = (
    "01-text-to-model.png", "02-tokenization.png", "03-word2vec.png",
    "04-rnn-gates.png", "05-seq2seq-attention.png", "06-attention-math.png",
    "07-transformer.png", "08-train-generate-mask.png",
    "09-pretraining-objectives.png", "10-hf-workflow.png",
    "11-gated-state-flow.png", "12-multihead-attention.png",
    "13-position-encoding.png", "14-bert-input-fields.png",
)


def convert(body):
    body = body.replace(GITHUB_SOURCE, "")
    return body.replace("网页已启用数学公式渲染。下载包中的正文需要", "本文需要")


if __name__ == "__main__":
    bundle(
        __doc__, name="nlp-huggingface",
        post="2026-10-22-nlp-huggingface-for-backend-engineers.md",
        target="nlp-huggingface-demo.zip", article=ARTICLE,
        sources=SOURCE_FILES, images=IMAGE_FILES, convert=convert,
    )
