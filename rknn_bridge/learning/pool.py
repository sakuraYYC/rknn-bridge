"""Short, bounded reuse of a verified adapter for consecutive local jobs."""

from contextlib import ExitStack, contextmanager
from threading import RLock, Timer

from . import models


class Pool:
    """Only one llama-server, only in the supervising process. Never retains a training engine."""

    def __init__(self, idle_seconds=45):
        self.idle_seconds = idle_seconds
        self.lock = RLock()
        self.idle = None
        self.session = None
        self.client = None
        self.stack = ExitStack()
        self.generation = 0
        self.loads = 0

    def _clear(self):
        self.generation += 1
        if self.idle:
            self.idle.cancel()
            self.idle = None
        self.stack.close()
        self.client = None
        self.session = None

    def release(self):
        with self.lock:
            self._clear()

    def _expire(self, generation):
        with self.lock:
            if generation == self.generation:
                self._clear()

    @contextmanager
    def use(self, engine, adapter, digest, expected, cancel):
        with self.lock:
            if models.of(engine).kind == "ollama":
                # A local tag can be replaced. Never retain the identity check or a GPU slot.
                self._clear()
                if engine.verify(cancel) != expected:
                    raise ValueError("本机 Ollama 引擎与验收版本不同。")
                with engine.open(adapter=adapter, cancel=cancel) as client:
                    self.loads += 1
                    yield client
                return
            try:
                self.generation += 1
                if self.idle:
                    self.idle.cancel()
                    self.idle = None
                stamp = engine.model.stat()
                key = (engine, digest, expected, stamp.st_size, stamp.st_mtime_ns, stamp.st_ino)
                if self.session != key:
                    self._clear()
                    if engine.verify(cancel) != expected:
                        raise ValueError("本机引擎与已验收的版本不匹配，请重新复测。")
                    self.client = self.stack.enter_context(engine.open(adapter=adapter, cancel=cancel))
                    self.session = key
                    self.loads += 1
                self.client.cancel = cancel
                yield self.client
            except BaseException:
                self._clear()
                raise
            else:
                self.client.cancel = None
                if self.idle_seconds <= 0:
                    self._clear()
                else:
                    self.idle = Timer(self.idle_seconds, self._expire, args=(self.generation,))
                    self.idle.daemon = True
                    self.idle.start()
