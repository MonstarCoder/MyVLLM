"""Bucketed CUDA graphs for the row-local feed-forward segment of decode."""
import torch

from myvllm.engine.scheduler import Phase


class DecodeBucket:
    def __init__(self, model, size):
        weight = model.embed_tokens.weight
        self.residual = weight.new_zeros(size, weight.shape[1])
        self.segments = {}
        device = weight.device
        current = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(current)
        try:
            with torch.cuda.device(device), torch.cuda.stream(stream):
                pool = torch.cuda.graph_pool_handle()
                for layer in model.layers:
                    # Initialize GEMM handles and kernels on the capture stream.
                    layer.feed_forward(self.residual)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool, stream=stream):
                        output = layer.feed_forward(self.residual)
                    self.segments[layer] = graph, output
        finally:
            # Protect input storage even if capture fails partway through a bucket.
            current.wait_stream(stream)

    def finish(self, layer, x, update):
        active = len(x)
        # The eager residual add directly fills the fixed graph input. All
        # following operations are row-local, so stale padding needs no reset.
        torch.add(x, update, out=self.residual[:active])
        graph, output = self.segments[layer]
        graph.replay()
        return output[:active]


class DecodeGraphs:
    def __init__(self, model, sizes):
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("decode graph bucket sizes must be positive integers")
        self.sizes = tuple(sorted(set(sizes)))
        self.model = model
        self.buckets = {}
        self.stream = None
        self.replays = 0

    def bucket_size(self, batch):
        size = next((width for width in self.sizes if width >= len(batch)), None)
        if size is None or not batch:
            return None
        if any(item.phase is not Phase.DECODE or len(item.token_ids) != 1 or not item.sample
               or item.uses_mtp or item.uses_dflash or item.verifies_draft for item in batch):
            return None
        return size

    def select(self, batch):
        device = self.model.embed_tokens.weight.device
        if device.type != "cuda" or torch.is_autocast_enabled("cuda"):
            return None
        size = self.bucket_size(batch)
        if size is None:
            return None
        # The scratch and outputs are shared between calls on this runner.
        current = torch.cuda.current_stream(device)
        if self.stream is None:
            self.stream = current
        if current != self.stream:
            return None
        if size not in self.buckets:
            try:
                self.buckets[size] = DecodeBucket(self.model, size)
            except torch.OutOfMemoryError:
                # Capture only uses scratch tensors. No request state was updated.
                self.buckets[size] = None
        return self.buckets[size]
