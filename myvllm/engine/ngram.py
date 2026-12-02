"""Request-local longest-suffix lookup for greedy draft proposals."""


def lookup_bounds(minimum: int | None, maximum: int | None) -> tuple[int, int]:
    if minimum is None and maximum is None:
        return 2, 5
    minimum = maximum if minimum is None else minimum
    maximum = minimum if maximum is None else maximum
    if type(minimum) is not int or type(maximum) is not int or not 1 <= minimum <= maximum:
        raise ValueError("prompt_lookup_min and prompt_lookup_max must satisfy 1 <= min <= max")
    return minimum, maximum


class NgramHistory:
    def __init__(self, prompt: tuple[int, ...], minimum: int, maximum: int):
        self.minimum, self.maximum = lookup_bounds(minimum, maximum)
        self.anchor_size = min(2, self.minimum)
        self.tokens: list[int] = []
        # Index only endpoints with a known successor, in chronological order.
        self.ends: dict[int | tuple[int, int], list[int]] = {}
        self.extend(prompt)

    def _anchor(self) -> int | tuple[int, int]:
        if self.anchor_size == 1:
            return self.tokens[-1]
        return self.tokens[-2], self.tokens[-1]

    def extend(self, tokens: tuple[int, ...]) -> None:
        history = self.tokens
        for token in tokens:
            if len(history) >= self.minimum:
                key = self._anchor()
                if key not in self.ends:
                    self.ends[key] = []
                self.ends[key].append(len(history) - 1)
            history.append(token)

    def propose(self, limit: int) -> tuple[int, ...]:
        history = self.tokens
        last = len(history) - 1
        longest = min(self.maximum, last)
        if limit < 1 or longest < self.minimum:
            return ()
        best = self.minimum - 1
        start = None
        compared = 0
        for end in self.ends.get(self._anchor(), ()):
            if end + 1 <= best:
                continue
            length = self.anchor_size
            while length < longest and length <= end and history[last - length] == history[end - length]:
                length += 1
            if length > best:
                best = length
                start = end + 1
                if best == longest:
                    break
            compared += length - self.anchor_size + 1
            if compared >= len(history):
                # Repeated long matches can revisit the same tokens many times.
                # Switch to a linear scan before that work exceeds another pass.
                start = self._linear_lookup(longest)
                break
        return () if start is None else tuple(history[start:start + limit])

    def _linear_lookup(self, longest: int) -> int | None:
        """A Z scan of the reversed history finds all matches of its suffix."""
        reverse = self.tokens[::-1]
        size = len(reverse)
        z = [0] * size
        left = right = 0  # [left, right) is a known copy of the pattern prefix.
        best = self.minimum
        start = None
        for offset in range(1, size):
            if size - offset < best:
                break
            width = min(right - offset, z[offset - left]) if offset < right else 0
            while width < longest and offset + width < size and reverse[width] == reverse[offset + width]:
                width += 1
            z[offset] = width
            if offset + width > right:
                left, right = offset, offset + width
            if width >= best:
                # Later offsets end earlier in the original history; ties win.
                best, start = width, size - offset
        return start
