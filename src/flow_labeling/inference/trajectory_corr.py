"""Avoid cloning a full correlation volume when appending trajectory-fill edges."""


class SegmentedCorrelation:
    def __init__(self, parts):
        self.parts = tuple(parts)

    def cat(self, other):
        tail = other.parts if isinstance(other, SegmentedCorrelation) else (other,)
        return type(self)(self.parts + tail)

    def _sizes(self):
        return tuple(block.corr_pyramid[0].shape[0] for block in self.parts)

    def __call__(self, coords):
        import torch

        sizes = self._sizes()
        if coords.ndim != 5 or coords.shape[0] != 1 or sum(sizes) != coords.shape[1]:
            raise ValueError('unexpected MegaSaM trajectory-fill edge layout')
        # The CUDA sampler operates on edges independently. Keep the original
        # edge order and concatenate its smaller outputs rather than volumes.
        return torch.cat([block(chunk) for block, chunk in zip(self.parts, coords.split(sizes, dim=1))], dim=1)

    def __getitem__(self, index):
        import torch

        sizes = self._sizes()
        if index.dtype != torch.bool or index.ndim != 1 or len(index) != sum(sizes):
            raise ValueError('expected a boolean trajectory-fill edge mask')
        selected = [block[mask] for block, mask in zip(self.parts, index.split(sizes)) if bool(mask.any())]
        if not selected:
            selected = [self.parts[0][index[:sizes[0]]]]
        return type(self)(selected)


def make_cat(native, *, max_concat_bytes=1 << 30):
    def concatenate(left, right):
        a, b = left.corr_pyramid[0], right.corr_pyramid[0]
        if (a.numel() + b.numel()) * a.element_size() <= max_concat_bytes:
            return native(left, right)
        if left.num_levels != right.num_levels or left.radius != right.radius or a.shape[1:] != b.shape[1:]:
            raise ValueError('incompatible MegaSaM correlation blocks')
        print(f'MegaSaM trajectory segmented correlation: {a.shape[0]}+{b.shape[0]} edges', flush=True)
        return SegmentedCorrelation((left, right))
    return concatenate
