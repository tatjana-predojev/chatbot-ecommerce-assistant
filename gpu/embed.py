"""Modal app `shop-embed`: turns texts into vectors with an open embedding model on an L4.

It has no command of its own: `pipeline/embed.py` starts it and it stops when that script ends. Only this file
is copied to the container, so it must not import from the other folders.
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

VERSIONS = {"torch": "2.16.0", "sentence-transformers": "6.3.0", "transformers": "5.27.1", "numpy": "2.5.5"}

app = modal.App("shop-embed")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(*[f"{name}=={version}" for name, version in VERSIONS.items()])
    .env({"HF_HOME": MODEL_DIR})
)
models = modal.Volume.from_name("shop-models", create_if_missing=True)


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
class Embedder:
    repo: str = modal.parameter()
    revision: str = modal.parameter()
    padding_side: str = modal.parameter()
    max_length: int = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        self.billed_until = time.monotonic()
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            self.repo,
            revision=self.revision,
            device="cuda",
            model_kwargs={"dtype": torch.float16},
            processor_kwargs={"padding_side": self.padding_side},
        )
        self.model.max_seq_length = self.max_length
        models.commit()
        self.model.encode(["warm-up"] * BATCH_SIZE)

    def _encode(self, texts: list[str], instruction: str, batch_size: int = BATCH_SIZE):
        # `encode` sorts the texts by length, so each batch has similar lengths, and restores the order.
        return self.model.encode(
            texts, prompt=instruction or None, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )

    def _seconds(self) -> float:
        """GPU seconds since the last call. The first call includes loading the model, but not the boot."""
        now = time.monotonic()
        seconds, self.billed_until = now - self.billed_until, now
        return seconds

    @modal.method()
    def embed(self, texts: list[str], instruction: str) -> dict:
        vectors = self._encode(texts, instruction)
        return {"vectors": vectors, "gpu_seconds": self._seconds()}

    @modal.method()
    def latency(self, queries: list[str], instruction: str) -> dict:
        """Milliseconds to embed each query, one at a time."""
        times = []
        for query in queries:
            start = time.perf_counter()
            self._encode([query], instruction)
            times.append(1000 * (time.perf_counter() - start))
        return {"times": times, "gpu_seconds": self._seconds()}

    @modal.method()
    def smoke(self, texts: list[str], repeated: int) -> dict:
        """Measure the speed, count the tokens, and embed the first `repeated` texts again one by one."""
        start = time.monotonic()
        vectors = self._encode(texts, "")
        encode_seconds = time.monotonic() - start
        tokenizer = self.model.tokenizer
        tokens = [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
        longest = texts[tokens.index(max(tokens))]
        kept = self.model.preprocess([longest])["input_ids"][0].tolist()
        return {
            "vectors": vectors,
            "alone": self._encode(texts[:repeated], "", batch_size=1),
            "encode_seconds": encode_seconds,
            "tokens": tokens,
            "longest_kept": len(kept),
            "last_token": tokenizer.convert_ids_to_tokens(kept[-1]),
            "padding_side": tokenizer.padding_side,
            "gpu_seconds": self._seconds(),
        }
