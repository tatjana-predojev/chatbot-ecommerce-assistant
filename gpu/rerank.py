"""Modal app `shop-rerank`: scores pairs of a query and a product text with a reranker on an L4.

It has no command of its own: `pipeline/rerank.py` and `eval/latency.py` start it, and it stops when that script
ends. The functions also run on a laptop CPU, which `eval/latency.py` uses. Only this file is copied to the
container, so it must not import from the other folders.
"""

import time

import modal

GPU = "L4"
CPU_CORES = 4
MEMORY_GIB = 16
# Modal prices per second on 29 December 2026: GPU, CPU cores and memory.
USD_PER_SECOND = 0.000206 + CPU_CORES * 0.0000131 + MEMORY_GIB * 0.00000222
# Seconds for loading the model and, separately, for each call. This limits the cost of a job that hangs.
TIMEOUT = 300
BATCH_SIZE = 128
MODEL_DIR = "/models"
# More than the query, the product and the prompt can need, so that the library never cuts anything itself.
LIBRARY_LIMIT = 1024

VERSIONS = {"torch": "2.16.0", "sentence-transformers": "6.3.0", "transformers": "5.27.1", "numpy": "2.5.5"}

app = modal.App("shop-rerank")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*[f"{name}=={version}" for name, version in VERSIONS.items()])
    .env({"HF_HOME": MODEL_DIR})
)
models = modal.Volume.from_name("shop-models", create_if_missing=True)

Pair = tuple[str, str]


def cut_products(tokenizer, pairs: list[Pair], max_length: int) -> list[Pair]:
    """Cut only the product texts, so that query and product together have at most `max_length` tokens."""
    queries = tokenizer([query for query, _ in pairs], add_special_tokens=False)["input_ids"]
    products = tokenizer([text for _, text in pairs], add_special_tokens=False, return_offsets_mapping=True)
    result = []
    for (query, text), query_tokens, offsets in zip(pairs, queries, products["offset_mapping"], strict=True):
        room = max(max_length - len(query_tokens), 0)
        if len(offsets) > room:
            text = text[: offsets[room - 1][1]] if room else ""
        result.append((query, text))
    return result


def load_model(repo: str, revision: str, padding_side: str, instruction: str, device: str):
    """The reranker, in half precision on a GPU and in full precision on a CPU."""
    import torch
    from sentence_transformers import CrossEncoder

    prompts = {"prompts": {"shop": instruction}, "default_prompt_name": "shop"} if instruction else {}
    return CrossEncoder(
        repo,
        revision=revision or None,  # a model trained here is a folder without a revision
        device=device,
        max_length=LIBRARY_LIMIT,
        model_kwargs={"dtype": torch.float16 if device == "cuda" else torch.float32},
        processor_kwargs={"padding_side": padding_side},
        # Raw scores. A sigmoid would round high scores to the same number.
        activation_fn=torch.nn.Identity(),
        **prompts,
    )


def special_tokens(model, instruction: str) -> int:
    """Tokens that count towards the maximum length. A prompt comes on top of it."""
    return 0 if instruction else model.tokenizer.num_special_tokens_to_add(pair=True)


def predict(model, pairs: list[Pair], max_length: int, instruction: str, batch_size: int = BATCH_SIZE):
    pairs = cut_products(model.tokenizer, pairs, max_length - special_tokens(model, instruction))
    # `predict` sorts the pairs by length, so each batch has similar lengths, and restores the order.
    return model.predict(pairs, batch_size=batch_size, show_progress_bar=False)


def time_queries(model, queries: list[list[Pair]], warm_up: int, max_length: int, instruction: str) -> list[float]:
    """Milliseconds to score all pairs of each query, one query at a time, after some unmeasured ones."""
    times = []
    for pairs in [*queries[:warm_up], *queries]:
        start = time.perf_counter()
        predict(model, pairs, max_length, instruction)
        times.append(1000 * (time.perf_counter() - start))
    return times[warm_up:]


@app.cls(
    image=image,
    gpu=GPU,
    cpu=CPU_CORES,
    memory=MEMORY_GIB * 1024,
    volumes={MODEL_DIR: models},
    max_containers=1,
    timeout=TIMEOUT,
    startup_timeout=TIMEOUT,
    scaledown_window=30,
)
class Reranker:
    repo: str = modal.parameter()
    revision: str = modal.parameter()
    padding_side: str = modal.parameter()
    instruction: str = modal.parameter()
    max_length: int = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        self.billed_until = time.monotonic()
        self.model = load_model(self.repo, self.revision, self.padding_side, self.instruction, "cuda")
        models.commit()
        self._predict([("warm-up", "warm-up")] * BATCH_SIZE)

    def _predict(self, pairs: list[Pair], batch_size: int = BATCH_SIZE):
        return predict(self.model, pairs, self.max_length, self.instruction, batch_size)

    def _seconds(self) -> float:
        """GPU seconds since the last call. The first call includes loading the model, but not the boot."""
        now = time.monotonic()
        seconds, self.billed_until = now - self.billed_until, now
        return seconds

    @modal.method()
    def score(self, pairs: list[Pair]) -> dict:
        scores = self._predict(pairs)
        return {"scores": scores, "gpu_seconds": self._seconds()}

    @modal.method()
    def latency(self, queries: list[list[Pair]], warm_up: int) -> dict:
        times = time_queries(self.model, queries, warm_up, self.max_length, self.instruction)
        return {"times": times, "gpu_seconds": self._seconds()}

    @modal.method()
    def smoke(self, pairs: list[Pair], repeated: int, invented: list[Pair]) -> dict:
        """Measure the speed, score the first `repeated` pairs again one by one, and show what the model reads."""
        start = time.monotonic()
        scores = self._predict(pairs)
        predict_seconds = time.monotonic() - start
        tokenizer = self.model.tokenizer
        room = self.max_length - special_tokens(self.model, self.instruction)
        cut = cut_products(tokenizer, pairs, room)
        lengths = [int(self.model.preprocess([pair])["input_ids"].shape[1]) for pair in cut[:repeated]]
        long_pair = (invented[0][0], " ".join([invented[0][1]] * 100))
        short, long = (
            self.model.preprocess(cut_products(tokenizer, [pair], room), prompt=self.instruction or None)["input_ids"][0]
            for pair in (invented[0], long_pair)
        )
        return {
            "scores": scores,
            "alone": self._predict(pairs[:repeated], batch_size=1),
            "invented": self._predict(invented),
            "predict_seconds": predict_seconds,
            "share_cut": sum(a != b for a, b in zip(pairs, cut, strict=True)) / len(pairs),
            "longest_input": max(lengths),
            "short_input": tokenizer.decode(short),
            "long_input_tokens": len(long),
            "long_input_end": tokenizer.decode(long[-20:]),
            "padding_side": tokenizer.padding_side,
            "gpu_seconds": self._seconds(),
        }
