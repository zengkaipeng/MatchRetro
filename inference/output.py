import json
import os


class IncrementalPredictionWriter:
    """Accumulate prediction records and periodically rewrite one JSON file."""

    def __init__(self, output_path, args, write_every):
        if write_every <= 0:
            raise ValueError("write_every must be positive")
        self.output_path = output_path
        self.args = dict(vars(args))
        self.write_every = write_every
        self.records = []
        self._pending = 0

        output_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(output_dir, exist_ok=True)

    def extend(self, records):
        records = list(records)
        self.records.extend(records)
        self._pending += len(records)
        if self._pending >= self.write_every:
            self._pending %= self.write_every
            self.flush()

    def flush(self):
        with open(self.output_path, "w") as fout:
            json.dump(
                {"args": self.args, "answer": self.records},
                fout,
                indent=4,
            )

    def finalize(self):
        self.flush()
