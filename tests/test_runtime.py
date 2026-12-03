from robofinals_lite.newton.runtime import skip_clean_wrench_resets


def test_wrench_reset_skips_only_clean_inactive_full_resets():
    class Composer:
        active = False
        _dirty = False

        def __init__(self):
            self.calls = []

        def reset(self, env_ids=None, env_mask=None):
            self.calls.append((env_ids, env_mask))
            if env_ids is None and env_mask is None:
                self.active = self._dirty = False

    composer = Composer()
    skip_clean_wrench_resets(composer)
    composer.reset()
    assert composer.calls == []
    for active, dirty in [(True, False), (False, True), (True, True)]:
        composer.active, composer._dirty = active, dirty
        before = len(composer.calls)
        composer.reset()
        assert len(composer.calls) == before + 1
        composer.reset()
        assert len(composer.calls) == before + 1
    composer.reset([1])
    composer.reset(env_mask="mask")
    assert composer.calls[-2:] == [([1], None), (None, "mask")]
