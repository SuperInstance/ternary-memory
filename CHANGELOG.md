# Changelog

## 0.1.1

- `LongTermMemory::merge` combines variances. It kept this side's, so merging one 0 with one 10 gave a standard deviation of 0 instead of 5.
- `ShortTermMemory::drain` returns entries oldest first. After the ring wrapped, consolidation could evict a newer episode before an older one, and `consolidate_selective` scrambled the order of what it kept.
- `ShortTermMemory` and `EpisodicMemory` with capacity 0 no longer panic (fixed in the source, not in the published 0.1.0).
- `EpisodicMemory::new` with a huge limit no longer fails with "capacity overflow".
