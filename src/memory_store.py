"""In-memory replacement for the few Redis commands this project uses, for backtests and unit tests."""


class MemoryStore:
    def __init__(self):
        self.flushall()

    def flushall(self):
        self.strings, self.hashes, self.zsets = {}, {}, {}

    @staticmethod
    def _encode(value):
        if value is None or isinstance(value, bool) or not isinstance(value, (str, int, float)):
            raise TypeError(f"Redis cannot store {value!r}")  # real redis-py raises DataError
        return str(value)

    async def flushdb(self):
        self.flushall()

    async def set(self, key, value, ex=None):
        self.strings[key] = self._encode(value)

    async def get(self, key):
        return self.strings.get(key)

    async def delete(self, key):
        for store in (self.strings, self.hashes, self.zsets):
            store.pop(key, None)

    async def hset(self, key, field=None, value=None, mapping=None):
        items = dict(mapping or {})
        if field is not None:
            items[field] = value
        if not items:
            raise TypeError("hset needs at least one field")
        self.hashes.setdefault(key, {}).update({f: self._encode(v) for f, v in items.items()})

    async def hget(self, key, field):
        return self.hashes.get(key, {}).get(field)

    async def hgetall(self, key):
        return dict(self.hashes.get(key, {}))

    async def hdel(self, key, field):
        self.hashes.get(key, {}).pop(field, None)

    async def zadd(self, key, mapping):
        self.zsets.setdefault(key, {}).update(mapping)

    async def zcard(self, key):
        return len(self.zsets.get(key, {}))

    def _sorted(self, key):
        return sorted(self.zsets.get(key, {}).items(), key=lambda item: (item[1], item[0]))

    async def zrange(self, key, start, end, byscore=False):
        assert byscore, "only byscore ranges are used"
        return [member for member, score in self._sorted(key) if start <= score <= end]

    async def zrevrange(self, key, start, end):
        return [member for member, _ in reversed(self._sorted(key))][start:end + 1]

    async def aclose(self):
        pass
