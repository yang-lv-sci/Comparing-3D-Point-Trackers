"""Exact native 4RC taps captured before the global block overwrites local rows."""


class Arc4FeatureJournal:
    """Only the verified 4RC `first` reference path uses this ordered journal.

    Calls from the block owner are strictly in flattened batch/view/token order.
    The 4-level host cap is distinct from the current attention workspace.
    """
    LAYERS = (19, 27, 33, 39)

    def __init__(self, x, norm, *, max_host_bytes):
        import torch

        if (torch.is_grad_enabled() or x.ndim != 4 or not all(x.shape) or x.shape[2] < 3
                or x.dtype != torch.float32 or not x.is_contiguous()
                or type(norm) is not torch.nn.LayerNorm or norm.training
                or norm.normalized_shape != (x.shape[-1],) or type(max_host_bytes) is not int or max_host_bytes < 1):
            raise ValueError('unexpected native 4RC export layout, norm or inference scope')
        self.bytes = len(self.LAYERS) * 2 * x.numel() * x.element_size()
        if self.bytes > max_host_bytes:
            raise MemoryError(f'four 4RC feature levels need {self.bytes} host bytes')
        self.shape, self.dtype, self.device = x.shape, x.dtype, x.device
        self.norm = norm
        self._levels = []
        self._active = None
        self._cursor = 0

    def begin(self, layer):
        import torch

        index = len(self._levels)
        if self._active is not None or index >= len(self.LAYERS) or layer != self.LAYERS[index]:
            raise ValueError('unexpected 4RC feature layer or unfinished previous layer')
        b, s, n, c = self.shape
        kwargs = dict(device='cpu', dtype=self.dtype)
        self._active = (torch.empty((b, s, n-2, 2*c), **kwargs),
                        torch.empty((b, s, 2*c), **kwargs), torch.empty((b, s, 2*c), **kwargs))
        self._cursor = 0

    def capture(self, batch, left, right, local, global_):
        b, s, n, c = self.shape
        if (self._active is None or not 0 <= batch < b or not 0 <= left < right <= s*n
                or self._cursor != batch*s*n + left):
            raise ValueError('unexpected 4RC feature row order')
        if any(t.shape != (1,right-left,c) or t.device != self.device or t.dtype != self.dtype
               for t in (local,global_)):
            raise ValueError('unexpected 4RC native feature tile')
        patches, camera, time = self._active
        start = left
        while left < right:
            view, token = divmod(left,n)
            index = left-start
            if token < 2:
                special = (camera if token == 0 else time)[batch,view]
                special[:c].copy_(local[0,index]); special[c:].copy_(global_[0,index])
                left += 1
                continue
            stop = min(right,(view+1)*n)
            normal = self.norm(global_[0,index:stop-start])
            if normal.dtype != self.dtype or normal.shape != (stop-left,c):
                raise ValueError('unexpected native 4RC global patch normalization')
            dst = patches[batch,view,token-2:token-2+stop-left]
            dst[:,:c].copy_(local[0,index:stop-start]); dst[:,c:].copy_(normal)
            del normal, dst
            left = stop
        self._cursor = batch*s*n + right

    def end(self):
        b,s,n,_ = self.shape
        if self._active is None or self._cursor != b*s*n:
            raise ValueError('incomplete 4RC feature layer')
        self._levels.append(self._active)
        self._active = None

    def finish(self):
        if self._active is not None or len(self._levels) != len(self.LAYERS):
            raise ValueError('incomplete ordered 4RC feature levels')
        return tuple(self._levels)
