"""Replay staggered CPU requests with identical scheduling and count actual forwards."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

from myvllm import Engine
from myvllm.models.loader import load_text_model
from myvllm.runner import TorchRunner


class SerialRunner(TorchRunner):
    def execute(self, batch):
        result = {}
        for item in batch:
            result.update(super().execute((item,)))
        return result


def replay(model, backend):
    runner = backend(model, kv_blocks=8, block_size=2)
    engine = Engine(runner, token_budget=4)
    rows, outputs, occupancy = [], {}, []
    elapsed = 0.0
    arrivals = [([760, 6511, 314], 3), ([760, 6511, 314, 9338, 369], 2), ([760], 1)]
    def record(module, inputs):
        rows.append(len(inputs[0]))

    with model.register_forward_pre_hook(record):
        step = 0
        while step < len(arrivals) or engine.has_requests:
            if step < len(arrivals):
                prompt, limit = arrivals[step]
                outputs[engine.add_request(prompt, max_new_tokens=limit)] = []
            start = perf_counter()
            events = engine.step()
            elapsed += perf_counter() - start
            for event in events:
                outputs[event.request_id].append(event.token_id)
            occupancy.append((8 - runner.paged_kv.pool.num_free_blocks, len(runner.gdn_pool._active)))
            step += 1
    return outputs, rows, occupancy, elapsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    model = load_text_model(parser.parse_args().model)
    timings = {SerialRunner: [], TorchRunner: []}
    reference = None
    for run in range(4):
        for backend in ((SerialRunner, TorchRunner) if run % 2 == 0 else (TorchRunner, SerialRunner)):
            outputs, rows, occupancy, elapsed = replay(model, backend)
            if reference is None:
                reference = outputs, occupancy
            assert (outputs, occupancy) == reference
            if run == 0:
                print(f"{backend.__name__}: forward_rows={rows} occupancy={occupancy} outputs={outputs}", flush=True)
            else:
                timings[backend].append(elapsed)
    for backend, samples in timings.items():
        print(f"{backend.__name__}: median_step_total={median(samples):.3f}s", flush=True)
