"""Source-bound, single-device gradient-cache lineage for compact E5-large.

Original producers/consumers stay immutable. Private module instances preserve
all existing admission, retention, grants and native/inference validators.
Counted substitutions isolate outputs and change full-loss backward execution.
Root microbatches are explicit and may change padding/kernel arithmetic. CPU
helper parity is not a claim of native/CUDA/quality equivalence.
"""
from __future__ import annotations

import ast
import copy
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
FORMAT = 'phase2-encoder-gradcache-lineage-v1'
POLICY = {
    'schema': 'phase2-current-root-gradient-cache-v1',
    'query_root_rows': 8,
    'document_root_rows': 8,
    'representation_lifetime': 'one complete accumulation batch, current weights only',
    'loss': 'unchanged full actual Q-by-D multi-positive masked loss, scaled once for accumulation',
    'optimizer': 'unchanged one clipped update after all accumulation batches',
    'partition': 'same root partitions in graphless collection and differentiable replay',
    'rng': 'per-root-microbatch CPU/explicit-device CUDA capture and forked replay',
    'accounting': 'canonical logical exposures unchanged; separately report native model entries and pad-inclusive input slots by phase; entries are not full-forward FLOPs',
}
ORIGINAL_SOURCES = {
    'encoder_compact': '090c7588edb2ceb574d9c140e226a2dad18b0e4c2c71f0a639d5130f887e00af',
    'encoder_compact_native': '258b5df7551dc9dc147f7cb542d3773519ec9fe007d16e57acc71f85b346ec22',
}


def _private(name):
    path = BASE / (name + '.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != ORIGINAL_SOURCES[name]:
        raise ValueError('Immutable compact dependency changed: ' + name)
    spec = importlib.util.spec_from_file_location('_phase2_gradcache_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _replace(tree, specifications):
    rules = [(ast.dump(ast.parse(before).body[0], include_attributes=False),
              ast.parse(after).body) for before, after in specifications]
    counts = [0] * len(rules)

    class Adapter(ast.NodeTransformer):
        def visit(self, node):
            if isinstance(node, ast.stmt):
                value = ast.dump(node, include_attributes=False)
                for index, (expected, replacement) in enumerate(rules):
                    if value == expected:
                        counts[index] += 1
                        return copy.deepcopy(replacement)
            return super().visit(node)

    result = Adapter().visit(copy.deepcopy(tree))
    if counts != [1] * len(rules):
        raise ValueError('Unreviewed gradient-cache source shape: ' + str(counts))
    ast.fix_missing_locations(result)
    return result


def _training_tree(original, backend):
    if backend != 'large':
        raise ValueError('This distinct lineage supports only the pinned E5-large backend')
    upstream_tree, upstream = original(backend)
    replacements = [
        ("out = OUTPUT_ROOT / 'runs' / cfg['run_id']",
         "out = OUTPUT_ROOT / 'runs' / 'gradient_cache_v1' / cfg['run_id']"),
        ('query_vectors = model.queries(queries)', 'query_vectors = None'),
        ('document_vectors = model.documents(documents)', 'document_vectors = None'),
        ("loss, hit = contrastive_loss(query_vectors, document_vectors, allowed, positives, cfg['temperature'])",
         'loss, hit, cache_work = _gradient_cache_batch(model, queries, documents, allowed, positives, cfg, work, step, accumulation)'),
        ("(loss / cfg['gradient_accumulation_steps']).backward()",
         "batch['gradient_cache_work'] = cache_work"),
    ]
    tree = _replace(upstream_tree, replacements)
    return tree, {
        'upstream': upstream,
        'executed_ast_sha256': hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest(),
        'counted_replacements': [{'before': before, 'after': after, 'count': 1} for before, after in replacements],
        'gradient_cache': copy.deepcopy(POLICY),
        'unchanged': ['input admission/sampler/full positive and allowed axes',
                      'neural parameters and loss formula', 'optimizer/scheduler/clipping/update boundary',
                      'logical exposures and selection/recovery format'],
        'changed': ['isolated run subnamespace', 'root execution partition, graph lifetime, extra forward work and floating-point accumulation order'],
    }


def _gradient_cache_batch(model, queries, documents, allowed, positives, cfg, work, step, accumulation):
    import torch
    cached_backward = _wrapper()._original_module('contrastive_gradcache').cached_backward

    # Loss and all model definitions come from the exact upstream private backend.
    native = _wrapper()._original_module('adapt_encoder')
    devices = () if model.encoder.device.type == 'cpu' else (model.encoder.device.index
               if model.encoder.device.index is not None else torch.cuda.current_device(),)
    query_chunks = [queries[start:start + POLICY['query_root_rows']]
                    for start in range(0, len(queries), POLICY['query_root_rows'])]
    document_chunks = [documents[start:start + POLICY['document_root_rows']]
                       for start in range(0, len(documents), POLICY['document_root_rows'])]
    counts = {}
    phase = {'role': None, 'kind': None, 'inside_callback': False}
    metrics = {}

    def observe(_module, args, kwargs):
        ids = kwargs.get('input_ids')
        if ids is None:
            ids = args[0]
        kind = phase['kind'] if phase['inside_callback'] else 'checkpoint_rematerialization'
        key = kind + '_' + phase['role']
        row = counts.setdefault(key, {'native_forward_entries': 0, 'pad_inclusive_input_slots': 0})
        row['native_forward_entries'] += 1
        row['pad_inclusive_input_slots'] += ids.numel()

    def encode(rows, role):
        phase.update(role=role, kind='replay' if torch.is_grad_enabled() else 'collection', inside_callback=True)
        try:
            return model.queries(rows) if role == 'query' else model.documents(rows)
        finally:
            phase['inside_callback'] = False

    def loss_fn(q, d):
        loss, hit = native.contrastive_loss(q, d, allowed, positives, cfg['temperature'])
        metrics.update(loss=loss.detach(), hit=hit)
        return loss / cfg['gradient_accumulation_steps']

    work('gradient_cache_batch_start', step=step, accumulation_index=accumulation,
         logical_queries=len(queries), actual_candidates=len(documents), policy=POLICY)
    hook = model.encoder.model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        cached_backward(lambda rows: encode(rows, 'query'), query_chunks,
                        lambda rows: encode(rows, 'document'), document_chunks,
                        loss_fn, cuda_devices=devices)
    except BaseException as error:
        try:
            work('gradient_cache_batch_failed', step=step, accumulation_index=accumulation,
                 entered_native_work=counts, error_type=type(error).__name__)
        except OSError:
            pass  # Preserve the original failure if its bounded journal is full.
        raise
    finally:
        hook.remove()
    stats = {'schema': 'phase2-gradient-cache-work-v1', 'phases': counts,
             'logical_queries': len(queries), 'actual_candidates': len(documents),
             'query_root_microbatches': len(query_chunks), 'document_root_microbatches': len(document_chunks),
             'counting_boundary': 'Actual model forward entries and pad-inclusive token slots, including partial checkpoint re-entry; not FLOPs or exclusive GPU cost'}
    work('gradient_cache_batch_complete', step=step, accumulation_index=accumulation, gradient_cache_work=stats)
    return metrics['loss'], metrics['hit'], stats


@lru_cache(maxsize=1)
def _wrapper():
    wrapper = _private('encoder_compact')
    native = _private('encoder_compact_native')
    wrapper.MODULE = MODULE
    wrapper.FORMAT = FORMAT
    # An old unbound operational grant cannot authorize this new algorithm.
    wrapper._PARENT_CPU_SHA = None
    wrapper.__doc__ = __doc__
    wrapper.SOURCE_PATHS = {**wrapper.SOURCE_PATHS,
                            'encoder_gradcache': MODULE,
                            'contrastive_gradcache': BASE / 'contrastive_gradcache.py'}
    original_module = wrapper._original_module
    wrapper._original_module = lambda name: native if name == 'encoder_compact_native' else original_module(name)
    original_tree = wrapper._training_tree
    wrapper._training_tree = lambda backend: _training_tree(original_tree, backend)
    original_validate = wrapper.validate_declaration

    def validate(declaration, *, metadata_only=False):
        if (type(declaration) is not dict
                or set(declaration) != wrapper._DECLARATION_KEYS | {'gradient_cache'}
                or declaration.get('gradient_cache') != POLICY
                or declaration.get('backend') != 'large'):
            raise ValueError('Explicit exact large gradient-cache declaration required')
        return original_validate({key: value for key, value in declaration.items() if key != 'gradient_cache'},
                                 metadata_only=metadata_only)

    wrapper.validate_declaration = validate
    source = ast.parse((BASE / 'encoder_compact.py').read_text())
    bind_nodes = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'bind_config']
    if len(bind_nodes) != 1:
        raise ValueError('Original compact binding function changed')
    bind_tree = _replace(ast.Module(body=bind_nodes, type_ignores=[]), [
        ('validate_declaration(declaration)',
         "declaration['gradient_cache'] = copy.deepcopy(GRADIENT_CACHE_POLICY)\nvalidate_declaration(declaration)")])
    wrapper.GRADIENT_CACHE_POLICY = POLICY
    exec(compile(bind_tree, str(MODULE) + '#counted_binding', 'exec'), vars(wrapper))
    original_backend = wrapper._training_backend

    def backend(declaration, budget):
        namespace = original_backend(declaration, budget)
        namespace['_gradient_cache_batch'] = _gradient_cache_batch
        return namespace

    wrapper._training_backend = backend
    original_directory = wrapper.run_directory
    original_train = wrapper.train

    def run_directory(run_id):
        original = original_directory(run_id)
        lineage = original.parent / 'gradient_cache_v1'
        directory = lineage / original.name
        if lineage.is_symlink() or directory.is_symlink():
            raise ValueError('Gradient-cache run directories cannot alias another lineage')
        return directory

    def guarded_train(declaration, *, grant, resume=False, stop_after=None):
        # Ownership checks precede the old failure logger, which appends to any
        # existing run directory. Rejected collisions/resumes must never write.
        cfg = validate(declaration)
        directory = run_directory(cfg['run_id'])
        if directory.exists():
            if not resume:
                raise FileExistsError('A fresh gradient-cache run directory is required')
            previous = wrapper._read_config(directory / 'resolved.json')
            if wrapper.validate_resolved(previous) != declaration:
                raise ValueError('Resume does not belong to this exact gradient-cache lineage')
        elif resume:
            raise FileNotFoundError('No gradient-cache run exists to resume')
        return original_train(declaration, grant=grant, resume=resume, stop_after=stop_after)

    wrapper.run_directory = run_directory
    wrapper.train = guarded_train
    # These are private objects, never changes to imported original modules.
    # Native consumers retain their original counted neural/storage adapters.
    native._wrapper = lambda: wrapper

    def native_directory(value):
        if not isinstance(value, (str, Path)) or not str(value):
            raise ValueError('An explicit gradient-cache run directory is required')
        candidate = Path(value).expanduser()
        if candidate.is_symlink():
            raise ValueError('Gradient-cache native directories cannot be aliases')
        path = candidate.resolve(strict=True)
        expected = run_directory(path.name).resolve(strict=False)
        if path != expected or not path.is_dir():
            raise ValueError('Only the isolated gradient_cache_v1/<run_id> producer is admitted')
        wrapper._guard_paths(tuple(path / name for name in ('latest.json', 'resolved.json', 'population.json')))
        return path

    native._run_directory = native_directory
    native.MODULE = MODULE
    native.BINDING_FORMAT = 'encoder-gradcache-inference-binding-v1'
    native.BACKEND_FORMAT = 'encoder-gradcache-native-backend-v1'
    return wrapper


def bind_config(*args, **kwargs):
    return _wrapper().bind_config(*args, **kwargs)


def validate_declaration(*args, **kwargs):
    return _wrapper().validate_declaration(*args, **kwargs)


def train(*args, **kwargs):
    return _wrapper().train(*args, **kwargs)


def bind_native_dev(*args, **kwargs):
    return _wrapper().bind_native_dev(*args, **kwargs)


def run_native_dev(*args, **kwargs):
    return _wrapper().run_native_dev(*args, **kwargs)


def bind_inference(*args, **kwargs):
    return _wrapper().bind_inference(*args, **kwargs)


def load_inference(*args, **kwargs):
    return _wrapper().load_inference(*args, **kwargs)


if __name__ == '__main__':
    _wrapper().main()
