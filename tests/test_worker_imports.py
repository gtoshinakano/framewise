"""The workers' images have no FastAPI: nothing a worker can import may import it (stdlib, runs on the host too).

Ep 6 (2026-12-24): the consistency review's delivery rule imported ``review_agent_lines`` inside the function, which
pulled in ``review_agent`` → ``cut_needs`` → FastAPI, and all 59 reviews of a batch failed in the inference worker. The
unit tests never saw it because the test image has FastAPI. This walks every relative import, the ones inside
functions too, from each worker's entry module.
"""
import ast
from pathlib import Path
import unittest

APP = Path(__file__).resolve().parents[1] / 'backend' / 'app'
WORKERS = ('inference_worker', 'aux_worker', 'audio_worker')
WEB = ('fastapi', 'starlette')
# Lazy imports a worker can reach only on paths that run in the API process (its media worker or a route). Add an edge
# here only with that reason; never to quiet a real worker path.
API_ONLY = {
    ('review_decisions', 'main'),          # review_decisions.queue: called by routes and batch runs (API)
    ('agent_log', 'triage'),               # agent_log.settle: called by edit routes and cut_previews (API media worker)
    ('worker', 'brief'),                   # brief_export: an API media-worker pipeline
    ('job_kinds', 'brief'),                # brief_export's gather/inputs/invalidate: the same pipeline
    ('job_kinds', 'episode_requests'),     # episode requests: an API media-worker pipeline
}


def _module(name):
    path = APP / (name.replace('.', '/') + '.py')
    if not path.exists():
        path = APP / name.replace('.', '/') / '__init__.py'
    return ast.parse(path.read_text()) if path.exists() else None


def _imports_web(tree):
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] in WEB:
            return True
        if isinstance(node, ast.Import) and any(alias.name.split('.')[0] in WEB for alias in node.names):
            return True
    return False


def _relative(name, tree):
    package = name.split('.')[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package[:len(package) - (node.level - 1)] if node.level > 1 else package
            if node.module:
                yield '.'.join(base + node.module.split('.'))
            else:
                yield from ('.'.join(base + [alias.name]) for alias in node.names)


def web_chains():
    seen, parent, todo, chains = set(), {}, list(WORKERS), []
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        tree = _module(name)
        if tree is None:
            continue
        if _imports_web(tree):
            chain = [name]
            while chain[-1] in parent:
                chain.append(parent[chain[-1]])
            chains.append(' <- '.join(chain))
            continue
        for dependency in _relative(name, tree):
            if dependency not in seen and (name, dependency) not in API_ONLY:
                parent.setdefault(dependency, name)
                todo.append(dependency)
    return chains, seen


class WorkerImportsTest(unittest.TestCase):
    def test_no_worker_path_imports_fastapi(self):
        chains, seen = web_chains()
        self.assertGreater(len(seen), 50)  # the walk really followed the imports
        self.assertEqual(chains, [], 'a worker would import FastAPI through: ' + '; '.join(chains))

    def test_the_api_only_edges_still_exist(self):
        for source, target in API_ONLY:
            names = set(_relative(source, _module(source)))
            self.assertIn(target, names, f'{source} no longer imports {target}: remove the edge from API_ONLY')


if __name__ == '__main__':
    unittest.main()
