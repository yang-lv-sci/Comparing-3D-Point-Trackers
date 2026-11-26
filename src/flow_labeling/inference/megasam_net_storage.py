"""Store full-frame BA edge recurrence on the host; retain native GPU update groups."""
import hashlib
import inspect
from pathlib import Path
from textwrap import dedent

THRESHOLD_BYTES = 2 << 30
FACTOR_GRAPH_SHA256 = '6fe46041e266d1b0bf0d3c28f93fa69b523b31e333f9f6a832f646e123a363d5'


def init_net(graph, edge_ids, *, max_device_bytes=THRESHOLD_BYTES):
    tensor = graph.video.nets
    needed = edge_ids.numel() * tensor[0].numel() * tensor.element_size()
    if graph.corr_impl == 'alt' and needed > max_device_bytes:
        print(f'MegaSaM recurrent edges on CPU: {edge_ids.numel()} edges, {needed / 2**30:.2f} GiB', flush=True)
        return tensor.detach().cpu().index_select(0, edge_ids.cpu()).unsqueeze(0)
    return tensor[edge_ids].to(graph.device).unsqueeze(0)


def append_net(graph, net):
    import torch

    if graph.net is None:
        return net
    before = graph.net
    if graph.corr_impl == 'alt' and (before.device.type == 'cpu' or net.device.type == 'cpu'
            or (before.numel() + net.numel()) * net.element_size() > THRESHOLD_BYTES):
        return torch.cat((before.cpu(), net.cpu()), dim=1)
    return torch.cat((before, net), dim=1)


def read_net(graph, mask):
    return graph.net[:, mask.to(graph.net.device)].to(graph.device)


def write_net(graph, mask, net):
    graph.net[:, mask.to(graph.net.device)] = net.to(graph.net.device)


def _rewrite(cls, name, changes):
    original = inspect.unwrap(getattr(cls, name))
    source = dedent(inspect.getsource(original))
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f'MegaSaM {name} no longer has expected recurrence anchor {old!r}')
        source = source.replace(old, new, 1)
    namespace = {**original.__globals__, '_init_net': init_net, '_append_net': append_net,
                 '_read_net': read_net, '_write_net': write_net}
    exec(compile(source, f'<pinned MegaSaM host recurrence {name}>', 'exec'), namespace)
    return namespace[name]


def install(cls):
    """Adapt only the fixed upstream source and return original methods for cleanup."""
    source_path = Path(inspect.getsourcefile(cls))
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != FACTOR_GRAPH_SHA256:
        raise ValueError('unexpected pinned MegaSaM factor graph source')
    changes = {
        'add_factors': [('self.__filter_repeated_edges(', 'self._FactorGraph__filter_repeated_edges('),
                        ('self.video.nets[ii].to(self.device).unsqueeze(0)', '_init_net(self,ii)'),
                        ('net if self.net is None else torch.cat([self.net, net], 1)', '_append_net(self,net)')],
        'rm_factors': [('self.net[:, ~mask]', 'self.net[:, (~mask).to(self.net.device)]')],
        'update_lowmem': [('self.net[:, v],', '_read_net(self,v),'),
                          ('self.net[:, v] = net', '_write_net(self,v,net)')],
    }
    previous = {name: getattr(cls, name) for name in changes}
    replacement = {name: _rewrite(cls, name, edits) for name, edits in changes.items()}
    for name, method in replacement.items():
        setattr(cls, name, method)
    return previous
